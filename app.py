import io
import re
import fitz  # PyMuPDF
import streamlit as st
from typing import List, Tuple, Dict, Set

# Optional parsers
try:
    import docx2txt
except Exception:
    docx2txt = None

try:
    from docx import Document  # python-docx
except Exception:
    Document = None

# Optional embeddings
from functools import lru_cache

@st.cache_resource(show_spinner=False)
def load_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return model
    except Exception as e:
        st.warning(
            "Semantic model could not be loaded. Semantic similarity will be disabled.\n" + str(e)
        )
        return None


def read_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with fitz.open(stream=io.BytesIO(file_bytes), filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def read_docx(file_bytes: bytes) -> str:
    # Prefer docx2txt for layout, fallback to python-docx
    if docx2txt is not None:
        with io.BytesIO(file_bytes) as f:
            # docx2txt needs a file path. Workaround: write to temp bytes.
            # However Streamlit runs ephemeral; instead fallback to python-docx if needed.
            try:
                import tempfile, os
                with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
                    tmp.write(file_bytes)
                    tmp_path = tmp.name
                text = docx2txt.process(tmp_path) or ""
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
                return text
            except Exception:
                pass
    if Document is not None:
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)
    raise RuntimeError("No DOCX reader available. Please install python-docx or docx2txt.")


def read_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return file_bytes.decode("latin-1")
        except Exception:
            return file_bytes.decode(errors="ignore")


def extract_resume_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    file_bytes = uploaded_file.read()
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return read_pdf(file_bytes)
    elif name.endswith(".docx"):
        return read_docx(file_bytes)
    elif name.endswith(".txt"):
        return read_txt(file_bytes)
    else:
        # Try to detect by MIME
        if uploaded_file.type == "application/pdf":
            return read_pdf(file_bytes)
        return read_txt(file_bytes)


# -------- JD Parsing ---------
JD_REQUIRED_HEADINGS = [
    "requirements",
    "required skills",
    "must have",
    "must-have",
    "qualifications",
]

JD_OPTIONAL_HEADINGS = [
    "nice to have",
    "nice-to-have",
    "optional",
    "preferred",
    "good to have",
]


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_skills(text: str) -> List[str]:
    # Split by commas or semicolons or newlines, keep phrases, strip punctuation
    if not text:
        return []
    parts = re.split(r"[\n;,]", text)
    skills = []
    for p in parts:
        s = normalize_space(p)
        s = s.strip("-•*・· ")
        if s:
            skills.append(s)
    # de-duplicate preserving order (case-insensitive)
    seen = set()
    out = []
    for s in skills:
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def auto_extract_skills_from_jd(jd_text: str) -> Tuple[List[str], List[str]]:
    # Naive heuristic: collect lines under headings until blank line or next heading
    required, optional = [], []
    lines = [l.strip() for l in jd_text.splitlines()]
    target = None
    buffer = []

    def flush_to_target():
        nonlocal buffer, required, optional
        text = "\n".join(buffer)
        skills = split_skills(text)
        if target == "req":
            required.extend(skills)
        elif target == "opt":
            optional.extend(skills)
        buffer = []

    for line in lines:
        low = line.lower()
        if any(h in low for h in JD_REQUIRED_HEADINGS):
            flush_to_target()
            target = "req"
            # If line has a colon, collect after it as inline list too
            after = line.split(":", 1)
            if len(after) > 1:
                buffer.append(after[1])
            continue
        if any(h in low for h in JD_OPTIONAL_HEADINGS):
            flush_to_target()
            target = "opt"
            after = line.split(":", 1)
            if len(after) > 1:
                buffer.append(after[1])
            continue

        # Accumulate bullets or comma-separated items while in a section
        if target in {"req", "opt"}:
            if low == "" or re.match(r"^[A-Za-z].*: *$", line):
                # blank line or new heading-like line
                flush_to_target()
                target = None
            else:
                buffer.append(line)
    flush_to_target()

    # Fallback: if nothing found, attempt to extract nouns-like words as skills? Too noisy.
    return split_skills(", ".join(required)), split_skills(", ".join(optional))


# -------- Matching Logic ---------

def normalize_text_for_matching(text: str) -> str:
    t = text.lower()
    # remove extra spaces and common punctuation
    t = re.sub(r"[\t\r]+", " ", t)
    return t


def hard_match_skills(resume_text: str, skills: List[str]) -> Set[str]:
    rt = normalize_text_for_matching(resume_text)
    matched = set()
    for s in skills:
        s_norm = normalize_space(s).lower()
        if not s_norm:
            continue
        # exact phrase search
        if s_norm in rt:
            matched.add(s)
        else:
            # Also try simple variations: spaces around + basic punctuation removed
            s_alt = re.sub(r"[+/#]+", " ", s_norm)
            s_alt = normalize_space(s_alt)
            if s_alt and s_alt in rt:
                matched.add(s)
    return matched


def compute_score(matched_required: int, total_required: int, matched_optional: int, total_optional: int) -> int:
    req_cov = matched_required / total_required if total_required else 1.0
    opt_cov = matched_optional / total_optional if total_optional else 0.0
    score = 100 * (0.7 * req_cov + 0.3 * opt_cov)
    return int(round(min(100, max(0, score))))


def verdict_from_score(score: int) -> str:
    if score >= 80:
        return "High"
    if score >= 50:
        return "Medium"
    return "Low"


def compute_semantic_boost(resume_text: str, missing: List[str], model, threshold: float = 0.6, max_boost: int = 10) -> Tuple[int, Dict[str, float]]:
    if model is None or not missing or not resume_text.strip():
        return 0, {}
    # Embed resume as a single document and each missing skill term
    try:
        from sentence_transformers.util import cos_sim
    except Exception:
        return 0, {}
    resume_emb = model.encode([resume_text], normalize_embeddings=True)[0]
    skills_emb = model.encode(missing, normalize_embeddings=True)
    sims = cos_sim([resume_emb], skills_emb).tolist()[0]
    soft_hits = {skill: sim for skill, sim in zip(missing, sims) if sim >= threshold}
    # Map similarity to boost proportionally up to max_boost, capped by number of soft hits
    if not soft_hits:
        return 0, {}
    # e.g., each soft hit contributes equally up to max_boost
    per_hit = max_boost / len(missing)
    boost = int(round(min(max_boost, per_hit * len(soft_hits))))
    return boost, soft_hits


# -------- Streamlit UI ---------

def main():
    st.set_page_config(page_title="Automated Resume Relevance Check System", layout="wide")
    st.title("Automated Resume Relevance Check System")
    st.caption("Paste a Job Description, upload a Resume, and get a relevance score with insights.")

    with st.sidebar:
        st.header("Analysis Options")
        use_semantic = st.checkbox("Use semantic similarity (sentence-transformers)", value=False,
                                   help="May download a small model on first run (~80MB).")
        semantic_threshold = st.slider("Semantic match threshold", 0.5, 0.9, 0.6, 0.01)
        st.divider()
        st.markdown("**Skill Extraction**")
        manual_override = st.checkbox("Manually provide skills lists", value=False,
                                      help="Override automatic extraction from JD.")

    col1, col2 = st.columns(2)
    with col1:
        jd_text = st.text_area("Job Description (JD)", height=280,
                               placeholder="Paste the full job description here, including Requirements / Nice to Have sections...")
    with col2:
        uploaded = st.file_uploader("Upload Resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=False)
        if uploaded is not None and uploaded.size > 5 * 1024 * 1024:
            st.warning("Large file detected. Parsing may take longer.")

    st.divider()

    if manual_override:
        c1, c2 = st.columns(2)
        with c1:
            req_input = st.text_area("Required skills (comma/semicolon separated)")
        with c2:
            opt_input = st.text_area("Optional skills (comma/semicolon separated)")
        req_skills = split_skills(req_input)
        opt_skills = split_skills(opt_input)
    else:
        req_skills, opt_skills = auto_extract_skills_from_jd(jd_text)

    skills_expander = st.expander("Review detected skills", expanded=True)
    with skills_expander:
        c1, c2 = st.columns(2)
        with c1:
            st.write("Required skills detected:")
            if req_skills:
                st.code("\n".join(req_skills))
            else:
                st.info("No required skills detected.")
        with c2:
            st.write("Optional skills detected:")
            if opt_skills:
                st.code("\n".join(opt_skills))
            else:
                st.info("No optional skills detected.")

    analyze = st.button("Analyze Resume", type="primary", use_container_width=True,
                        disabled=not (jd_text.strip() and uploaded is not None))

    if analyze:
        with st.spinner("Extracting resume text..."):
            resume_text = extract_resume_text(uploaded)
        if not resume_text.strip():
            st.error("Could not extract text from the resume. Please try a different file or format.")
            st.stop()

        # Hard matches
        matched_req = hard_match_skills(resume_text, req_skills)
        matched_opt = hard_match_skills(resume_text, opt_skills)
        missing_req = [s for s in req_skills if s not in matched_req]
        missing_opt = [s for s in opt_skills if s not in matched_opt]

        base_score = compute_score(len(matched_req), len(req_skills), len(matched_opt), len(opt_skills))

        sem_boost = 0
        soft_hits_req: Dict[str, float] = {}
        soft_hits_opt: Dict[str, float] = {}
        if use_semantic:
            model = load_embedder()
            if model is not None:
                boost_req, soft_req = compute_semantic_boost(resume_text, missing_req, model, semantic_threshold)
                boost_opt, soft_opt = compute_semantic_boost(resume_text, missing_opt, model, semantic_threshold)
                sem_boost = min(10, boost_req + boost_opt)
                soft_hits_req = soft_req
                soft_hits_opt = soft_opt

        final_score = min(100, base_score + sem_boost)
        v = verdict_from_score(final_score)

        # Suggestions
        suggestions = []
        if missing_req:
            suggestions.append(
                f"Add concrete examples and keywords for required skills: {', '.join(missing_req[:10])}{'...' if len(missing_req) > 10 else ''}"
            )
        if missing_opt:
            suggestions.append(
                f"Consider including optional skills if applicable: {', '.join(missing_opt[:10])}{'...' if len(missing_opt) > 10 else ''}"
            )
        if use_semantic and (soft_hits_req or soft_hits_opt):
            suggestions.append(
                "Your resume may implicitly cover some skills. Add explicit phrasing for: "
                + ", ".join(list(soft_hits_req.keys()) + list(soft_hits_opt.keys()))
            )
        if not suggestions:
            suggestions.append("Resume appears well-aligned. Tailor the summary and experience bullets to mirror the JD wording.")

        # -------- Display --------
        st.subheader("Results")
        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric("Relevance Score", f"{final_score}/100")
        with k2:
            st.metric("Verdict", v)
        with k3:
            st.metric("Semantic Boost", f"+{sem_boost}" if use_semantic else "+0")
        st.progress(final_score / 100)

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Matched Required Skills**")
            if matched_req:
                st.success(", ".join(sorted(matched_req, key=str.lower)))
            else:
                st.info("None matched")
            st.markdown("**Missing Required Skills**")
            if missing_req:
                st.error(", ".join(missing_req))
            else:
                st.success("None missing")
        with c2:
            st.markdown("**Matched Optional Skills**")
            if matched_opt:
                st.success(", ".join(sorted(matched_opt, key=str.lower)))
            else:
                st.info("None matched")
            st.markdown("**Missing Optional Skills**")
            if missing_opt:
                st.warning(", ".join(missing_opt))
            else:
                st.success("None missing")

        if use_semantic and (soft_hits_req or soft_hits_opt):
            st.markdown("---")
            st.subheader("Semantic Matches (implicit coverage)")
            for skill, sim in sorted({**soft_hits_req, **soft_hits_opt}.items(), key=lambda x: -x[1]):
                st.write(f"{skill}: similarity {sim:.2f}")

        st.markdown("---")
        st.subheader("Suggestions for Improvement")
        for s in suggestions:
            st.write(f"- {s}")


if __name__ == "__main__":
    main()
