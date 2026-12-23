"""Dynamic Technical & Behavioral Interview Question Generator (Issue #84).

Generates tailored interview preparation questions grounded in the candidate's
actual resume projects, experience context, claimed skills, and identified job
description skill gaps.

Categories:
1. Deep-Dive Technical Questions: Grounded in candidate project architectures,
   claimed technologies, and measurable claims.
2. Skill-Gap Probe Questions: Testing foundational readiness in missing or
   semantically adjacent job description requirements.
3. Behavioral / Scenario Questions: STAR-method situational prompts calibrated
   to inferred candidate seniority (Junior, Mid-Level, Senior/Lead).
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import extract_skills

DIFFICULTY_LEVELS = ("Junior", "Mid-Level", "Senior/Lead")

CATEGORY_LABELS = {
    "deep_dive_technical": "Deep-Dive Technical",
    "skill_gap_probe": "Skill-Gap Probe",
    "behavioral_scenario": "Behavioral / Scenario",
}

# Technology-specific technical deep-dive & gap probe knowledge base.
# Each entry provides targeted technical angles and expected discussion rubrics.
SKILL_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "Python": {
        "deep_question": "In '{context}', how did you manage Python memory usage, dependency isolation, and error handling across modules?",
        "gap_question": "The role highlights Python, which is missing from your resume. Explain the difference between lists, tuples, and generators, and when generators improve memory efficiency.",
        "rubric": [
            "Mutable vs immutable structures, generator lazy evaluation, and time/space complexity",
            "Exception handling hierarchy, context managers (`with`), and clean virtual environments",
            "Concurrency trade-offs in Python (async I/O vs multiprocessing for CPU-bound work)",
        ],
    },
    "Flask": {
        "deep_question": "In '{context}', how did you organize your Flask blueprints, request validation, and database connection lifecycle under concurrent requests?",
        "gap_question": "The role asks for Flask, which is missing from your resume. How does Flask handle the request/application context, routing, and error middleware?",
        "rubric": [
            "Application factory pattern, Blueprints modularization, and WSGI serving (e.g. Gunicorn)",
            "Request validation, HTTP status code discipline, and centralized exception handlers",
            "Thread/process safety and avoiding blocking I/O inside request handlers",
        ],
    },
    "Django": {
        "deep_question": "While building '{context}' with Django, how did you prevent N+1 ORM queries and structure permissions or serializer validation?",
        "gap_question": "The target role requires Django. Explain Django's MVT architecture and how `select_related` vs `prefetch_related` optimize database access.",
        "rubric": [
            "ORM query optimization (`select_related` for FK vs `prefetch_related` for M2M)",
            "Middleware pipeline, CSRF protection, and database migrations",
            "Clean separation between views, serializers/forms, and business logic",
        ],
    },
    "React": {
        "deep_question": "In '{context}', how did you manage React component state, avoid unnecessary re-renders, and handle asynchronous API loading/error states?",
        "gap_question": "The target role requires React, which was not detected on your resume. Explain how React's Virtual DOM reconciliation and `useEffect` dependency arrays work.",
        "rubric": [
            "State ownership, lifting state vs context, and preventing stale closures in hooks",
            "Re-render optimization (`useMemo`, `useCallback`, stable list `key` props)",
            "Graceful loading, retry, and error-boundary UI handling",
        ],
    },
    "SQL": {
        "deep_question": "In '{context}', what indexing strategy, join design, and schema normalization choices did you make to keep SQL queries fast?",
        "gap_question": "The role requires SQL proficiency. Explain the difference between INNER JOIN and LEFT JOIN, and how composite indexes affect read vs write performance.",
        "rubric": [
            "B-tree index selectivity, column ordering in composite indexes, and `EXPLAIN` plans",
            "Normalization trade-offs vs strategic denormalization and transaction isolation (ACID)",
            "Preventing SQL injection via parameterized queries",
        ],
    },
    "PostgreSQL": {
        "deep_question": "For '{context}', why did you choose PostgreSQL and how would you diagnose a slow query or lock contention in production?",
        "gap_question": "The role emphasizes PostgreSQL. How do MVCC, transactions, and `EXPLAIN ANALYZE` help maintain consistency and diagnose bottlenecks?",
        "rubric": [
            "Reading `EXPLAIN ANALYZE` output (Sequential Scan vs Index Scan, actual rows vs cost)",
            "MVCC concurrency semantics, vacuuming, and connection pooling",
            "Appropriate use of constraints, JSONB vs relational columns, and partial indexes",
        ],
    },
    "Docker": {
        "deep_question": "How did you structure your Dockerfile in '{context}' to minimize image size, handle secrets securely, and ensure reproducible builds?",
        "gap_question": "The target role requires Docker, which is not listed on your resume. Explain the difference between a Docker image, container, and multi-stage build.",
        "rubric": [
            "Layer caching order (copying dependency manifests before source code) and multi-stage builds",
            "Non-root container execution and injecting runtime secrets via environment/secret mounts",
            "Container networking, healthchecks, and ephemeral vs persistent volume storage",
        ],
    },
    "Kubernetes": {
        "deep_question": "In '{context}', how did you configure Kubernetes liveness/readiness probes, resource limits, and rolling updates without dropping traffic?",
        "gap_question": "The job description requires Kubernetes, which is absent from your resume. Explain how Pods, ReplicaSets, Services, and Deployments work together.",
        "rubric": [
            "Declarative reconciliation loop, Pod scheduling, and Service discovery/DNS",
            "Readiness vs liveness probes and graceful `SIGTERM` shutdown handling",
            "Resource requests/limits, HorizontalPodAutoscaler, and zero-downtime rollouts",
        ],
    },
    "AWS": {
        "deep_question": "In '{context}', which AWS services did you combine, and how did you enforce least-privilege IAM permissions and cost controls?",
        "gap_question": "The role specifies AWS experience. Explain the difference between IAM roles and policies, and how VPC public vs private subnets protect workloads.",
        "rubric": [
            "IAM least-privilege roles (avoiding hardcoded access keys)",
            "Network isolation (public/private subnets, security groups) and managed storage/compute choices",
            "Observability via CloudWatch logs/alarms and fault tolerance across Availability Zones",
        ],
    },
    "REST API": {
        "deep_question": "In '{context}', how did you design idempotent REST endpoints, pagination, and consistent error contracts for API consumers?",
        "gap_question": "The role requires REST API design skills. Explain HTTP method idempotency (GET, PUT, POST, DELETE) and appropriate status codes (400, 401, 403, 404, 429, 500).",
        "rubric": [
            "Resource-oriented URI design, idempotency semantics, and semantic HTTP status codes",
            "Cursor vs offset pagination, rate limiting, and API versioning strategies",
            "Strict schema validation and structured error payloads",
        ],
    },
    "Machine Learning": {
        "deep_question": "In '{context}', how did you split your dataset to avoid data leakage, select evaluation metrics, and handle class imbalance or overfitting?",
        "gap_question": "The role lists Machine Learning, which is missing from your resume. Explain the bias-variance trade-off and why accuracy alone can mislead on imbalanced datasets.",
        "rubric": [
            "Train/validation/test isolation (fitting scalers/encoders only on training folds)",
            "Metric selection aligned to cost of errors (precision, recall, F1, ROC-AUC vs RMSE)",
            "Regularization, cross-validation, and detecting drift or overfitting",
        ],
    },
    "Deep Learning": {
        "deep_question": "In '{context}', how did you diagnose training instability, tune learning rates/regularization, and benchmark inference latency?",
        "gap_question": "The role mentions Deep Learning. Explain backpropagation, vanishing/exploding gradients, and how normalization or dropout stabilizes training.",
        "rubric": [
            "Activation functions, batch/layer normalization, dropout, and learning-rate schedules",
            "Monitoring training vs validation loss curves to separate underfitting from overfitting",
            "Model checkpointing, batch sizing, and inference optimization trade-offs",
        ],
    },
    "NLP": {
        "deep_question": "In '{context}', what tokenization, text cleaning, and embedding/chunking trade-offs did you make for domain-specific language?",
        "gap_question": "The target role mentions NLP. Compare sparse representations (TF-IDF) with dense contextual embeddings (Transformers) in search or matching tasks.",
        "rubric": [
            "Sparse lexical matching (BM25/TF-IDF) vs dense semantic vector similarity",
            "Handling noisy inputs, out-of-vocabulary terms, and sequence length limits",
            "Evaluating retrieval/classification quality with held-out benchmarks",
        ],
    },
    "Git": {
        "deep_question": "How did you manage branching, code reviews, and merge conflict resolution across collaborators in '{context}'?",
        "gap_question": "The role requires Git workflows. Explain the difference between `git merge` and `git rebase`, and when to avoid rebasing shared history.",
        "rubric": [
            "Clean commit hygiene, feature branching, and pull request review practices",
            "Merge vs rebase history trade-offs and safely resolving conflicts",
            "Using `git revert` / `git bisect` to isolate regressions without rewriting public history",
        ],
    },
    "CI/CD": {
        "deep_question": "In '{context}', what automated test, lint, and deployment gates ran in your CI/CD pipeline before shipping changes?",
        "gap_question": "The role asks for CI/CD experience. Describe the stages of a typical CI/CD pipeline and how automated rollback protects production.",
        "rubric": [
            "Fast feedback stages (lint -> unit tests -> integration tests -> build artifact -> deploy)",
            "Environment promotion, secret management, and reproducible artifacts",
            "Safe deployment patterns (blue/green, canary) and automated rollback triggers",
        ],
    },
}

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?x\b|\b\d+\s*(?:users|requests|clients|interns|engineers|students|ms|seconds)\b",
    re.IGNORECASE,
)

YEAR_RANGE_RE = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–—]\s*(19\d{2}|20\d{2}|present|current)\b", re.IGNORECASE)
YEARS_EXP_RE = re.compile(r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience\b", re.IGNORECASE)


def _extract_project_entries(resume_text: str, resume_sections: Dict[str, str]) -> List[Dict[str, Any]]:
    """Extract structured project summaries from the Projects section."""
    projects_text = (resume_sections.get("projects") or "").strip()
    if not projects_text:
        return []

    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", projects_text) if b.strip()]
    if len(raw_blocks) == 1:
        lines = [l.strip() for l in raw_blocks[0].splitlines() if l.strip()]
        blocks: List[str] = []
        current: List[str] = []
        for line in lines:
            is_bullet = line[0] in ("•", "-", "*", "▪", "◦")
            looks_like_title = (not is_bullet and len(line) <= 65 and not line.endswith(".")) or bool(
                re.match(r"^(?:\d+[\.\)]|project\s*\d*[:\-])\s*", line, re.IGNORECASE)
            )
            if looks_like_title and current:
                blocks.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append("\n".join(current))
    else:
        blocks = raw_blocks

    entries: List[Dict[str, Any]] = []
    for block in blocks:
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        raw_title = re.sub(r"^[\s#*\-•▪●◦■~_:]+|[\s*#\-~_:]+$", "", lines[0]).strip()
        raw_title = re.sub(r"^(?:project\s*\d*[:\-]\s*|\d+[\.\)]\s*)", "", raw_title, flags=re.IGNORECASE).strip()
        # Strip inline stack/date suffix after '|' or '—' for a clean short display title
        title = re.split(r"\s*[|—]\s*", raw_title)[0].strip() or raw_title
        if len(title) > 55:
            title = title[:52].rstrip() + "..."

        techs = extract_skills(block)
        metrics = METRIC_RE.findall(block)
        entries.append({
            "title": title,
            "raw_text": block,
            "technologies": techs,
            "metrics": metrics,
        })

    return entries


def _infer_candidate_level(resume_text: str, resume_sections: Dict[str, str]) -> Tuple[str, Dict[str, Any]]:
    """Infer candidate experience level (Junior, Mid-Level, Senior/Lead) from resume cues."""
    lower = resume_text.lower()
    exp_text = (resume_sections.get("experience") or "").strip()
    intern_text = (resume_sections.get("internships") or "").strip()

    explicit_years = 0
    for match in YEARS_EXP_RE.findall(lower):
        try:
            explicit_years = max(explicit_years, int(match))
        except ValueError:
            pass

    has_senior_title = bool(
        re.search(r"\b(?:senior|sr\.?|lead|principal|staff|architect|engineering manager|tech lead)\b", lower)
    )
    has_mid_signals = bool(
        re.search(r"\b(?:software engineer|backend developer|frontend developer|full[- ]stack|data scientist)\b", exp_text.lower())
    )
    is_intern_only = (bool(intern_text) or "intern" in exp_text.lower()) and not has_senior_title and explicit_years < 2

    if has_senior_title or explicit_years >= 5:
        level = "Senior/Lead"
    elif explicit_years >= 2 or (exp_text and has_mid_signals and not is_intern_only):
        level = "Mid-Level"
    else:
        level = "Junior"

    # Extract notable action/experience lines for grounding behavioral questions
    exp_lines = [
        l.strip("•-*· \t")
        for l in (exp_text or intern_text or "").splitlines()
        if len(l.strip()) >= 20
    ]
    leadership_lines = [
        l for l in exp_lines
        if re.search(r"\b(?:led|mentored|managed|collaborated|coordinated|architected|team)\b", l, re.IGNORECASE)
    ]

    return level, {
        "explicit_years": explicit_years,
        "has_experience_section": bool(exp_text),
        "has_senior_title": has_senior_title,
        "exp_highlights": exp_lines[:3],
        "leadership_highlights": leadership_lines[:2],
        "metrics": METRIC_RE.findall(exp_text),
    }


def _make_question(
    q_id: str,
    category: str,
    difficulty: str,
    question: str,
    why_asked: str,
    discussion_points: List[str],
    focus_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "id": q_id,
        "category": category,
        "category_label": CATEGORY_LABELS[category],
        "difficulty": difficulty,
        "question": question,
        "why_asked": why_asked,
        "discussion_points": discussion_points,
        "focus_tags": focus_tags or [],
    }


def generate_interview_questions(
    resume_text: Optional[str],
    found_skills: Optional[List[str]] = None,
    resume_sections: Optional[Dict[str, str]] = None,
    job_match: Optional[Dict[str, Any]] = None,
    job_description: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate dynamic, grounded interview questions across Technical, Gap-Probe, and Behavioral categories."""
    raw = (resume_text or "").strip()
    if not raw:
        return {
            "total_questions": 0,
            "candidate_level": "Junior",
            "has_job_description": False,
            "context_summary": {
                "projects_analyzed": [],
                "skills_covered": [],
                "skill_gaps_targeted": [],
            },
            "categories": {k: [] for k in CATEGORY_LABELS},
            "grouped_by_difficulty": {d: [] for d in DIFFICULTY_LEVELS},
            "questions": [],
        }

    sections = resume_sections if resume_sections is not None else extract_sections(raw)
    skills = list(found_skills) if found_skills is not None else extract_skills(raw)
    projects = _extract_project_entries(raw, sections)
    candidate_level, exp_context = _infer_candidate_level(raw, sections)

    jd_info = job_match or {}
    has_jd = bool(jd_info.get("has_job_description") or (job_description and job_description.strip()))
    missing_skills: List[str] = list(jd_info.get("missing_skills") or [])
    semantically_related: List[Dict[str, Any]] = list(jd_info.get("semantically_related_skills") or [])

    questions: List[Dict[str, Any]] = []
    q_counter = 1

    def next_id() -> str:
        nonlocal q_counter
        qid = f"interview-q-{q_counter}"
        q_counter += 1
        return qid

    # ------------------------------------------------------------------
    # 1. Deep-Dive Technical Questions (from Projects & Claimed Technologies)
    # ------------------------------------------------------------------
    covered_techs = set()

    for proj_idx, proj in enumerate(projects[:3]):
        p_title = proj["title"]
        p_techs = proj["technologies"]
        p_metrics = proj["metrics"]

        # Choose difficulty based on project breadth / metrics / seniority
        if candidate_level == "Senior/Lead" or (len(p_techs) >= 4 and p_metrics):
            diff = "Senior/Lead" if candidate_level == "Senior/Lead" else "Mid-Level"
        elif len(p_techs) >= 2 or p_metrics:
            diff = "Mid-Level"
        else:
            diff = "Junior"

        primary_tech = p_techs[0] if p_techs else None
        if primary_tech and primary_tech in SKILL_KNOWLEDGE_BASE and primary_tech not in covered_techs:
            kb = SKILL_KNOWLEDGE_BASE[primary_tech]
            q_text = kb["deep_question"].format(context=p_title)
            if p_metrics:
                q_text += f" Additionally, how did you benchmark and validate the '{p_metrics[0]}' result?"
            rubric = list(kb["rubric"])
            if p_metrics:
                rubric.append(f"Baseline vs post-optimization methodology behind '{p_metrics[0]}'")
            covered_techs.add(primary_tech)
            why_text = (
                f"Generated from your project '{p_title}', which lists {primary_tech}"
                + (f" and claims metric '{p_metrics[0]}'" if p_metrics else "")
                + "."
            )
            tags = [p_title] + p_techs[:3]
        elif p_techs:
            tech_list_str = ", ".join(p_techs[:3])
            q_text = (
                f"Walk through the system architecture of '{p_title}' integrating {tech_list_str}. "
                f"What key design trade-offs did you make around data flow, reliability, and edge cases?"
            )
            if p_metrics:
                q_text += f" How did you measure the reported '{p_metrics[0]}' outcome?"
            rubric = [
                f"Component boundaries and integration contract between {tech_list_str}",
                "Failure handling, input validation, and performance bottlenecks",
                "Testing strategy and how you would evolve the design for higher load",
            ]
            covered_techs.update(p_techs[:2])
            why_text = f"Tailored to the technologies ({tech_list_str}) described in your '{p_title}' project."
            tags = [p_title] + p_techs[:3]
        else:
            q_text = (
                f"Your resume highlights '{p_title}'. Which specific core modules did you implement personally, "
                f"and how did you validate correctness and handle invalid inputs?"
            )
            rubric = [
                "Clear breakdown of personal implementation vs external libraries/teammates",
                "Core data model, control flow, and error/edge-case validation",
                "Concrete technical challenges overcome during development",
            ]
            why_text = f"Generated from project '{p_title}' in your Projects section to probe implementation ownership."
            tags = [p_title]

        questions.append(_make_question(
            next_id(),
            "deep_dive_technical",
            diff,
            q_text,
            why_text,
            rubric,
            focus_tags=tags,
        ))

    # Add deep-dive questions for high-signal claimed skills not yet probed via projects
    for skill in skills:
        if len([q for q in questions if q["category"] == "deep_dive_technical"]) >= 4:
            break
        if skill in covered_techs:
            continue
        if skill in SKILL_KNOWLEDGE_BASE:
            kb = SKILL_KNOWLEDGE_BASE[skill]
            context_label = (
                projects[0]["title"]
                if projects
                else ("your Work Experience" if exp_context["has_experience_section"] else "your claimed technical stack")
            )
            q_text = kb["deep_question"].format(context=context_label)
            diff = "Senior/Lead" if candidate_level == "Senior/Lead" else ("Mid-Level" if skill in ("Kubernetes", "AWS", "PostgreSQL", "Deep Learning") else "Junior")
            questions.append(_make_question(
                next_id(),
                "deep_dive_technical",
                diff,
                q_text,
                f"You explicitly list '{skill}' on your resume; interviewers validate practical depth on claimed stack items.",
                list(kb["rubric"]),
                focus_tags=[skill],
            ))
            covered_techs.add(skill)

    # Fallback deep-dive if resume had no KB skills and no projects
    if not any(q["category"] == "deep_dive_technical" for q in questions):
        skill_ref = ", ".join(skills[:3]) if skills else "your core technical stack"
        questions.append(_make_question(
            next_id(),
            "deep_dive_technical",
            candidate_level,
            f"Based on your background with {skill_ref}, describe the most complex technical system or workflow you have built and how you tested and debugged it.",
            f"Grounded in the skills extracted from your resume ({skill_ref}).",
            [
                "End-to-end architecture and component responsibilities",
                "Debugging workflow and root-cause isolation",
                "Testing and verification coverage",
            ],
            focus_tags=skills[:3],
        ))

    # ------------------------------------------------------------------
    # 2. Skill-Gap Probe Questions (from Missing & Semantically Related JD Skills)
    # ------------------------------------------------------------------
    gaps_targeted: List[str] = []

    for rel in semantically_related[:2]:
        req_sk = rel.get("required_skill", "")
        matched_sk = rel.get("matched_skill", "")
        sim_pct = rel.get("similarity", 0)
        if not req_sk:
            continue
        gaps_targeted.append(req_sk)
        kb = SKILL_KNOWLEDGE_BASE.get(req_sk)
        rubric = list(kb["rubric"]) if kb else [
            f"Core conceptual differences and shared foundations between {matched_sk} and {req_sk}",
            f"Concrete steps to ramp up cleanly on {req_sk} using existing {matched_sk} knowledge",
            f"Practical failure modes or production considerations specific to {req_sk}",
        ]
        questions.append(_make_question(
            next_id(),
            "skill_gap_probe",
            "Mid-Level",
            (
                f"The target job description emphasizes {req_sk}, whereas your resume highlights {matched_sk} "
                f"({sim_pct}% semantic overlap). How do concepts from {matched_sk} transfer to {req_sk}, "
                f"and what core {req_sk} differences would you account for first?"
            ),
            f"Asked because the JD requires '{req_sk}', which is missing by exact keyword match but semantically close to your listed '{matched_sk}'.",
            rubric,
            focus_tags=[f"JD Gap: {req_sk}", f"Related: {matched_sk}"],
        ))

    for miss_sk in missing_skills[:3]:
        if miss_sk in gaps_targeted:
            continue
        gaps_targeted.append(miss_sk)
        kb = SKILL_KNOWLEDGE_BASE.get(miss_sk)
        if kb:
            q_text = kb["gap_question"]
            rubric = list(kb["rubric"])
        else:
            anchor = skills[0] if skills else "your existing programming experience"
            q_text = (
                f"The job description requires '{miss_sk}', which was not detected on your resume. "
                f"Explain the core fundamentals of {miss_sk} and how your background in {anchor} helps you ramp up quickly."
            )
            rubric = [
                f"Accurate foundational definition and use-cases of {miss_sk}",
                f"Bridging mental models from {anchor} to {miss_sk}",
                "Practical awareness of common pitfalls when adopting it",
            ]
        questions.append(_make_question(
            next_id(),
            "skill_gap_probe",
            "Junior" if candidate_level == "Junior" else "Mid-Level",
            q_text,
            f"'{miss_sk}' appears in the target job description requirements but is absent from your extracted resume skills.",
            rubric,
            focus_tags=[f"Missing JD Skill: {miss_sk}"],
        ))

    # When no JD was provided (or zero missing skills), probe adjacent production readiness gaps
    if not gaps_targeted:
        adjacent_probes: List[Tuple[str, str, str, List[str]]] = []
        if "Docker" not in skills and any(s in skills for s in ("Python", "Flask", "Django", "Node.js")):
            adjacent_probes.append((
                "Docker",
                "Mid-Level",
                "Your resume lists backend web technologies without containerization (Docker). How would you containerize one of your services to guarantee environment parity between local dev and production?",
                [
                    "Writing lean multi-stage Dockerfiles and pinning base image/package versions",
                    "Externalizing config via environment variables rather than baking secrets into images",
                    "Health checks and dependency orchestration during startup",
                ],
            ))
        if "CI/CD" not in skills and skills:
            adjacent_probes.append((
                "CI/CD",
                "Junior" if candidate_level == "Junior" else "Mid-Level",
                "Your resume does not mention CI/CD automation. If you joined a team tomorrow, what automated checks would you add before merging pull requests?",
                [
                    "Automated linting/formatting, unit tests, and integration test stages",
                    "Preventing broken builds from reaching main branches via required checks",
                    "Safe secret handling and fast pipeline execution strategies",
                ],
            ))
        if not adjacent_probes:
            target_area = skills[0] if skills else "system reliability"
            adjacent_probes.append((
                target_area,
                "Mid-Level",
                f"Beyond basic usage of {target_area}, what edge cases, security risks, or observability blind spots would you audit before deploying to real users?",
                [
                    "Input sanitization, auth/permission boundaries, and failure mode analysis",
                    "Structured logging, metrics, and actionable alerting",
                    "Load testing and graceful degradation under traffic spikes",
                ],
            ))

        for area, diff, q_text, rubric in adjacent_probes[:2]:
            gaps_targeted.append(area)
            why_note = (
                f"All JD skills matched, so this probes adjacent production readiness around '{area}'."
                if has_jd
                else f"No job description was supplied; '{area}' was not listed alongside your core stack ({', '.join(skills[:3]) or 'general'}), making it a common screening probe."
            )
            questions.append(_make_question(
                next_id(),
                "skill_gap_probe",
                diff,
                q_text,
                why_note,
                rubric,
                focus_tags=[f"Readiness Gap: {area}"],
            ))

    # ------------------------------------------------------------------
    # 3. Behavioral / Scenario Questions (STAR-method calibrated to seniority)
    # ------------------------------------------------------------------
    primary_project = projects[0]["title"] if projects else "a recent technical project"
    exp_highlight = exp_context["exp_highlights"][0] if exp_context["exp_highlights"] else primary_project

    # Behavioral 1: Calibrated to candidate's actual inferred level
    if candidate_level == "Senior/Lead":
        beh_q1 = (
            f"Tell me about a high-stakes architectural trade-off or technical disagreement you navigated "
            f"(for example around '{exp_highlight[:60]}'). How did you align stakeholders and measure the outcome?"
        )
        beh_why1 = "Your resume indicates Senior/Lead seniority; interviewers evaluate technical leadership, influence without authority, and trade-off clarity."
        beh_rubric1 = [
            "Situation & Task: Clear stakes, competing constraints, and team/business context",
            "Action: Data-driven comparison of options, active listening, and consensus building",
            "Result: Measurable impact and lessons institutionalized for the team",
        ]
    elif candidate_level == "Mid-Level":
        beh_q1 = (
            f"Describe a challenging bug, performance bottleneck, or scope change you encountered while working on '{exp_highlight[:60]}'. "
            f"Using STAR, how did you diagnose it and communicate trade-offs to your team?"
        )
        beh_why1 = f"Calibrated to your Mid-Level experience profile referencing '{exp_highlight[:50]}'."
        beh_rubric1 = [
            "Situation & Task: Scope of failure/bottleneck and timeline pressure",
            "Action: Systematic debugging/profiling steps and proactive teammate communication",
            "Result: Quantified fix and preventive test/monitoring added afterward",
        ]
    else:
        beh_q1 = (
            f"While building '{primary_project}', tell me about a time you got stuck on an unfamiliar technology or unexpected error. "
            f"How did you break down the problem and deliver the solution on time?"
        )
        beh_why1 = f"Calibrated to an early-career/Junior profile grounded in your project '{primary_project}'."
        beh_rubric1 = [
            "Situation & Task: What blocked progress and what goal you needed to hit",
            "Action: Independent debugging, reading docs/logs, and asking targeted questions",
            "Result: Working delivery and what you changed in your workflow next time",
        ]

    questions.append(_make_question(
        next_id(),
        "behavioral_scenario",
        candidate_level,
        beh_q1,
        beh_why1,
        beh_rubric1,
        focus_tags=["STAR Method", candidate_level],
    ))

    # Behavioral 2: Collaboration / Leadership / Ownership scenario grounded in resume
    if exp_context["leadership_highlights"]:
        lead_ref = exp_context["leadership_highlights"][0][:65]
        q_collab = (
            f"Your resume notes '{lead_ref}'. Describe a situation where a teammate was blocked or disagreed with the implementation plan—"
            f"how did you coach or collaborate to keep delivery on track?"
        )
        why_collab = f"Directly references the collaboration/leadership cue detected in your experience ('{lead_ref}')."
        collab_diff = "Senior/Lead" if candidate_level == "Senior/Lead" else "Mid-Level"
    elif "Teamwork" in skills or "Leadership" in skills or "Communication" in skills:
        soft = next(s for s in ("Leadership", "Teamwork", "Communication") if s in skills)
        q_collab = (
            f"You highlight '{soft}' as a strength alongside your work on '{primary_project}'. "
            f"Walk through a time unclear requirements forced you to align teammates or stakeholders mid-sprint."
        )
        why_collab = f"Grounded in your listed soft skill '{soft}' and project context '{primary_project}'."
        collab_diff = "Mid-Level" if candidate_level != "Junior" else "Junior"
    else:
        gap_ref = gaps_targeted[0] if gaps_targeted else "a brand-new framework"
        q_collab = (
            f"Imagine you join this team and your first ticket requires shipping a feature using {gap_ref} within a tight sprint. "
            f"Walk through how you would ramp up, seek code review feedback, and de-risk delivery."
        )
        why_collab = f"Probes adaptability and structured onboarding behavior around '{gap_ref}'."
        collab_diff = "Junior"

    questions.append(_make_question(
        next_id(),
        "behavioral_scenario",
        collab_diff,
        q_collab,
        why_collab,
        [
            "Situation & Task: Clear collaboration conflict, ambiguity, or ramp-up constraint",
            "Action: Concrete communication, prioritization, and ownership behaviors",
            "Result: Positive team/delivery outcome without blaming others",
        ],
        focus_tags=["STAR Method", collab_diff],
    ))

    # Organize into categories and difficulty groups
    categories: Dict[str, List[Dict[str, Any]]] = {k: [] for k in CATEGORY_LABELS}
    grouped_by_difficulty: Dict[str, List[Dict[str, Any]]] = {d: [] for d in DIFFICULTY_LEVELS}

    for q in questions:
        categories[q["category"]].append(q)
        grouped_by_difficulty[q["difficulty"]].append(q)

    return {
        "total_questions": len(questions),
        "candidate_level": candidate_level,
        "has_job_description": has_jd,
        "context_summary": {
            "projects_analyzed": [p["title"] for p in projects[:3]],
            "skills_covered": sorted(covered_techs),
            "skill_gaps_targeted": gaps_targeted,
        },
        "categories": categories,
        "grouped_by_difficulty": grouped_by_difficulty,
        "questions": questions,
    }
