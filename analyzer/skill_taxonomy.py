"""Semantic Skill Equivalence Graph & Domain Normalization Engine (Issue #141).

Maintains a canonical directed graph of technical and professional skills with:
- Aliases & abbreviations (e.g., k8s -> Kubernetes, Postgres -> PostgreSQL, JS -> JavaScript)
- Parent-child domain relationships (e.g., PyTorch -> Deep Learning -> Machine Learning -> AI)
- Sibling / related skills within the same engineering domain

Helpers:
- normalize_skill(skill_name)
- are_equivalent(skill_a, skill_b, include_parent_child=False)
- expand_related_skills(skills, include_parents=True, include_siblings=False, include_children=False)
"""

from collections import deque
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Union

# Canonical skill equivalence & domain hierarchy graph.
# Each entry maps a canonical skill name to:
# - domain: high-level domain bucket
# - aliases: common abbreviations, misspellings, and formatting variants
# - parents: direct conceptual ancestors / parent technologies
# - related: closely related sibling technologies in the same domain
SKILL_GRAPH: Dict[str, Dict[str, Any]] = {
    # Programming Languages
    "Python": {
        "domain": "Programming Languages",
        "aliases": ["python3", "py", "python 3"],
        "parents": [],
        "related": ["Java", "Go", "JavaScript"],
    },
    "Java": {
        "domain": "Programming Languages",
        "aliases": ["jdk", "jvm"],
        "parents": [],
        "related": ["Python", "C#", "Kotlin", "Scala"],
    },
    "C++": {
        "domain": "Programming Languages",
        "aliases": ["cpp", "c plus plus"],
        "parents": ["C"],
        "related": ["C", "Rust"],
    },
    "C": {
        "domain": "Programming Languages",
        "aliases": ["c programming", "c language"],
        "parents": [],
        "related": ["C++", "Rust", "Linux"],
    },
    "C#": {
        "domain": "Programming Languages",
        "aliases": ["csharp", "c sharp"],
        "parents": [],
        "related": ["Java", "ASP.NET"],
    },
    "JavaScript": {
        "domain": "Programming Languages",
        "aliases": ["js", "ecmascript", "es6", "es2015"],
        "parents": [],
        "related": ["TypeScript", "HTML", "CSS"],
    },
    "TypeScript": {
        "domain": "Programming Languages",
        "aliases": ["ts"],
        "parents": ["JavaScript"],
        "related": ["JavaScript", "React", "Angular"],
    },
    "Go": {
        "domain": "Programming Languages",
        "aliases": ["golang"],
        "parents": [],
        "related": ["Python", "Rust", "Docker"],
    },
    "Rust": {
        "domain": "Programming Languages",
        "aliases": [],
        "parents": [],
        "related": ["C++", "C", "Go"],
    },
    "PHP": {
        "domain": "Programming Languages",
        "aliases": [],
        "parents": [],
        "related": ["HTML", "MySQL"],
    },
    "Ruby": {
        "domain": "Programming Languages",
        "aliases": ["ruby on rails", "ror"],
        "parents": [],
        "related": ["Python"],
    },
    "Swift": {
        "domain": "Programming Languages",
        "aliases": [],
        "parents": [],
        "related": ["Kotlin"],
    },
    "Kotlin": {
        "domain": "Programming Languages",
        "aliases": [],
        "parents": ["Java"],
        "related": ["Java", "Swift"],
    },
    "R": {
        "domain": "Programming Languages",
        "aliases": ["r programming", "r language"],
        "parents": [],
        "related": ["Python", "Data Analysis"],
    },
    "Scala": {
        "domain": "Programming Languages",
        "aliases": [],
        "parents": ["Java"],
        "related": ["Java"],
    },

    # Web Development
    "HTML": {
        "domain": "Web Development",
        "aliases": ["html5"],
        "parents": [],
        "related": ["CSS", "JavaScript"],
    },
    "CSS": {
        "domain": "Web Development",
        "aliases": ["css3"],
        "parents": [],
        "related": ["HTML", "Bootstrap", "Tailwind CSS"],
    },
    "React Native": {
        "domain": "Mobile Development",
        "aliases": [],
        "parents": [],
        "related": ["React", "JavaScript", "Flutter"],
    },
    "Flutter": {
        "domain": "Mobile Development",
        "aliases": [],
        "parents": [],
        "related": ["React Native", "Kotlin", "Swift"],
    },
    "React": {
        "domain": "Web Development",
        "aliases": ["react.js", "reactjs", "react js"],
        "parents": ["JavaScript"],
        "related": ["Next.js", "Vue", "Angular", "TypeScript"],
    },
    "Angular": {
        "domain": "Web Development",
        "aliases": ["angularjs", "angular.js", "angular js"],
        "parents": ["JavaScript", "TypeScript"],
        "related": ["React", "Vue"],
    },
    "Vue": {
        "domain": "Web Development",
        "aliases": ["vue.js", "vuejs", "vue js"],
        "parents": ["JavaScript"],
        "related": ["React", "Angular"],
    },
    "Next.js": {
        "domain": "Web Development",
        "aliases": ["nextjs", "next js"],
        "parents": ["React", "JavaScript"],
        "related": ["React", "Node.js", "TypeScript"],
    },
    "Node.js": {
        "domain": "Web Development",
        "aliases": ["nodejs", "node js", "node"],
        "parents": ["JavaScript"],
        "related": ["Express", "REST API", "TypeScript"],
    },
    "Express": {
        "domain": "Web Development",
        "aliases": ["express.js", "expressjs", "express js"],
        "parents": ["Node.js", "JavaScript", "REST API"],
        "related": ["Node.js", "Flask", "FastAPI"],
    },
    "Flask": {
        "domain": "Web Development",
        "aliases": [],
        "parents": ["Python", "REST API"],
        "related": ["Django", "FastAPI"],
    },
    "Django": {
        "domain": "Web Development",
        "aliases": ["drf", "django rest framework"],
        "parents": ["Python", "REST API"],
        "related": ["Flask", "FastAPI"],
    },
    "FastAPI": {
        "domain": "Web Development",
        "aliases": ["fast api"],
        "parents": ["Python", "REST API"],
        "related": ["Flask", "Django"],
    },
    "Spring Boot": {
        "domain": "Web Development",
        "aliases": ["springboot"],
        "parents": ["Java", "REST API"],
        "related": ["Microservices"],
    },
    "ASP.NET": {
        "domain": "Web Development",
        "aliases": ["asp net", "dotnet", ".net"],
        "parents": ["C#"],
        "related": ["Spring Boot"],
    },
    "Bootstrap": {
        "domain": "Web Development",
        "aliases": [],
        "parents": ["CSS"],
        "related": ["Tailwind CSS", "HTML"],
    },
    "Tailwind CSS": {
        "domain": "Web Development",
        "aliases": ["tailwind", "tailwindcss"],
        "parents": ["CSS"],
        "related": ["Bootstrap", "HTML"],
    },

    # Databases
    "SQL": {
        "domain": "Databases",
        "aliases": ["plsql", "pl/sql", "t-sql"],
        "parents": [],
        "related": ["PostgreSQL", "MySQL", "SQLite", "Oracle"],
    },
    "MySQL": {
        "domain": "Databases",
        "aliases": [],
        "parents": ["SQL"],
        "related": ["PostgreSQL", "SQLite"],
    },
    "PostgreSQL": {
        "domain": "Databases",
        "aliases": ["postgres", "postgre sql", "psql"],
        "parents": ["SQL"],
        "related": ["MySQL", "Oracle"],
    },
    "MongoDB": {
        "domain": "Databases",
        "aliases": ["mongo", "mongo db"],
        "parents": [],
        "related": ["Redis", "Cassandra", "DynamoDB"],
    },
    "Redis": {
        "domain": "Databases",
        "aliases": [],
        "parents": [],
        "related": ["MongoDB", "DynamoDB"],
    },
    "SQLite": {
        "domain": "Databases",
        "aliases": [],
        "parents": ["SQL"],
        "related": ["PostgreSQL", "MySQL"],
    },
    "Oracle": {
        "domain": "Databases",
        "aliases": ["oracle db", "oracle database"],
        "parents": ["SQL"],
        "related": ["PostgreSQL", "MySQL"],
    },
    "Cassandra": {
        "domain": "Databases",
        "aliases": [],
        "parents": [],
        "related": ["MongoDB", "DynamoDB"],
    },
    "DynamoDB": {
        "domain": "Databases",
        "aliases": ["dynamo db"],
        "parents": ["AWS"],
        "related": ["MongoDB", "Redis"],
    },

    # Cloud & DevOps
    "AWS": {
        "domain": "Cloud & DevOps",
        "aliases": ["amazon web services"],
        "parents": [],
        "related": ["GCP", "Azure", "Docker", "Terraform"],
    },
    "Azure": {
        "domain": "Cloud & DevOps",
        "aliases": ["microsoft azure"],
        "parents": [],
        "related": ["AWS", "GCP"],
    },
    "GCP": {
        "domain": "Cloud & DevOps",
        "aliases": ["google cloud platform"],
        "parents": [],
        "related": ["Google Cloud", "AWS", "Azure"],
    },
    "Google Cloud": {
        "domain": "Cloud & DevOps",
        "aliases": [],
        "parents": ["GCP"],
        "related": ["GCP", "AWS"],
    },
    "Firebase": {
        "domain": "Cloud & DevOps",
        "aliases": [],
        "parents": [],
        "related": ["Google Cloud"],
    },
    "Jenkins": {
        "domain": "Cloud & DevOps",
        "aliases": [],
        "parents": ["CI/CD"],
        "related": ["Docker", "GitLab"],
    },
    "Docker": {
        "domain": "Cloud & DevOps",
        "aliases": ["containers", "containerization"],
        "parents": [],
        "related": ["Kubernetes", "Linux", "CI/CD"],
    },
    "Kubernetes": {
        "domain": "Cloud & DevOps",
        "aliases": ["k8s", "kube"],
        "parents": ["Docker"],
        "related": ["Docker", "Terraform", "CI/CD"],
    },
    "Git": {
        "domain": "Cloud & DevOps",
        "aliases": [],
        "parents": [],
        "related": ["GitHub", "GitLab", "CI/CD"],
    },
    "GitHub": {
        "domain": "Cloud & DevOps",
        "aliases": [],
        "parents": ["Git"],
        "related": ["GitLab", "CI/CD"],
    },
    "GitLab": {
        "domain": "Cloud & DevOps",
        "aliases": [],
        "parents": ["Git"],
        "related": ["GitHub", "CI/CD"],
    },
    "CI/CD": {
        "domain": "Cloud & DevOps",
        "aliases": ["cicd", "ci cd", "continuous integration", "continuous deployment"],
        "parents": [],
        "related": ["Docker", "Kubernetes", "GitHub", "GitLab"],
    },
    "Linux": {
        "domain": "Cloud & DevOps",
        "aliases": ["unix", "ubuntu", "bash"],
        "parents": [],
        "related": ["Docker", "Kubernetes"],
    },
    "Terraform": {
        "domain": "Cloud & DevOps",
        "aliases": ["tf iac", "iac"],
        "parents": [],
        "related": ["AWS", "GCP", "Azure", "Kubernetes"],
    },

    # Data Science & AI
    "Machine Learning": {
        "domain": "Data Science & AI",
        "aliases": ["ml"],
        "parents": ["Artificial Intelligence"],
        "related": ["Deep Learning", "Data Analysis", "Scikit-Learn"],
    },
    "Deep Learning": {
        "domain": "Data Science & AI",
        "aliases": ["dl", "neural networks"],
        "parents": ["Machine Learning"],
        "related": ["PyTorch", "TensorFlow", "Keras"],
    },
    "Artificial Intelligence": {
        "domain": "Data Science & AI",
        "aliases": ["ai"],
        "parents": [],
        "related": ["Machine Learning", "Deep Learning", "NLP"],
    },
    "NLP": {
        "domain": "Data Science & AI",
        "aliases": ["natural language processing"],
        "parents": ["Machine Learning", "Artificial Intelligence"],
        "related": ["Deep Learning", "PyTorch", "TensorFlow"],
    },
    "Computer Vision": {
        "domain": "Data Science & AI",
        "aliases": ["cv"],
        "parents": ["Deep Learning", "Machine Learning"],
        "related": ["OpenCV", "PyTorch", "TensorFlow"],
    },
    "Data Analysis": {
        "domain": "Data Science & AI",
        "aliases": ["data analytics"],
        "parents": [],
        "related": ["Pandas", "NumPy", "SQL", "Excel"],
    },
    "Pandas": {
        "domain": "Data Science & AI",
        "aliases": [],
        "parents": ["Data Analysis", "Python"],
        "related": ["NumPy", "Matplotlib", "Scikit-Learn"],
    },
    "NumPy": {
        "domain": "Data Science & AI",
        "aliases": ["numpy"],
        "parents": ["Data Analysis", "Python"],
        "related": ["Pandas", "Matplotlib", "PyTorch"],
    },
    "Matplotlib": {
        "domain": "Data Science & AI",
        "aliases": [],
        "parents": ["Data Analysis", "Python"],
        "related": ["Pandas", "NumPy"],
    },
    "TensorFlow": {
        "domain": "Data Science & AI",
        "aliases": ["tf"],
        "parents": ["Deep Learning", "Python"],
        "related": ["PyTorch", "Keras"],
    },
    "PyTorch": {
        "domain": "Data Science & AI",
        "aliases": ["torch"],
        "parents": ["Deep Learning", "Python"],
        "related": ["TensorFlow", "Keras"],
    },
    "Keras": {
        "domain": "Data Science & AI",
        "aliases": [],
        "parents": ["Deep Learning", "TensorFlow"],
        "related": ["TensorFlow", "PyTorch"],
    },
    "Scikit-Learn": {
        "domain": "Data Science & AI",
        "aliases": ["sklearn", "scikit learn"],
        "parents": ["Machine Learning", "Python"],
        "related": ["Pandas", "NumPy"],
    },
    "OpenCV": {
        "domain": "Data Science & AI",
        "aliases": [],
        "parents": ["Computer Vision"],
        "related": ["Python", "PyTorch"],
    },

    # Tools
    "Excel": {
        "domain": "Tools",
        "aliases": ["microsoft excel", "ms excel", "advanced excel"],
        "parents": ["Data Analysis"],
        "related": ["Tableau", "Power BI"],
    },
    "Tableau": {
        "domain": "Tools",
        "aliases": [],
        "parents": ["Data Analysis"],
        "related": ["Power BI", "Excel"],
    },
    "Power BI": {
        "domain": "Tools",
        "aliases": ["powerbi"],
        "parents": ["Data Analysis"],
        "related": ["Tableau", "Excel"],
    },
    "Jira": {
        "domain": "Tools",
        "aliases": [],
        "parents": ["Agile"],
        "related": ["Scrum", "Git"],
    },
    "Postman": {
        "domain": "Tools",
        "aliases": [],
        "parents": ["REST API"],
        "related": ["GraphQL"],
    },
    "Selenium": {
        "domain": "Tools",
        "aliases": [],
        "parents": [],
        "related": ["Python", "Java"],
    },

    # Core Concepts
    "REST API": {
        "domain": "Core Concepts",
        "aliases": ["rest apis", "restful api", "restful apis", "restful", "rest"],
        "parents": [],
        "related": ["GraphQL", "Microservices"],
    },
    "GraphQL": {
        "domain": "Core Concepts",
        "aliases": [],
        "parents": [],
        "related": ["REST API"],
    },
    "Data Structures": {
        "domain": "Core Concepts",
        "aliases": ["data structure", "dsa"],
        "parents": [],
        "related": ["Algorithms", "OOP"],
    },
    "Algorithms": {
        "domain": "Core Concepts",
        "aliases": ["algorithm"],
        "parents": [],
        "related": ["Data Structures"],
    },
    "OOP": {
        "domain": "Core Concepts",
        "aliases": ["oops", "object oriented programming", "object-oriented programming", "object oriented"],
        "parents": [],
        "related": ["Java", "C++", "Python", "System Design"],
    },
    "Microservices": {
        "domain": "Core Concepts",
        "aliases": ["microservice"],
        "parents": ["System Design", "REST API"],
        "related": ["Docker", "Kubernetes"],
    },
    "System Design": {
        "domain": "Core Concepts",
        "aliases": ["distributed systems"],
        "parents": [],
        "related": ["Microservices", "REST API", "PostgreSQL", "Redis"],
    },
    "Agile": {
        "domain": "Core Concepts",
        "aliases": [],
        "parents": [],
        "related": ["Scrum", "Jira"],
    },
    "Scrum": {
        "domain": "Core Concepts",
        "aliases": [],
        "parents": ["Agile"],
        "related": ["Agile", "Jira"],
    },

    # Soft Skills
    "Communication": {
        "domain": "Soft Skills",
        "aliases": [],
        "parents": [],
        "related": ["Teamwork", "Leadership"],
    },
    "Problem Solving": {
        "domain": "Soft Skills",
        "aliases": ["problem solver", "problem-solving"],
        "parents": [],
        "related": ["Algorithms", "Data Structures"],
    },
    "Teamwork": {
        "domain": "Soft Skills",
        "aliases": ["team work", "team player", "collaboration"],
        "parents": [],
        "related": ["Communication", "Leadership"],
    },
    "Leadership": {
        "domain": "Soft Skills",
        "aliases": ["team leadership", "mentoring"],
        "parents": [],
        "related": ["Communication", "Teamwork"],
    },
}


def _collapse_key(term: str) -> str:
    """Create a punctuation/whitespace-folded lookup key for matching variants."""
    cleaned = term.strip().lower()
    return re.sub(r"[\s.\-_/]+", "", cleaned)


# Build fast lookup maps once at import time
_CANONICAL_LOOKUP: Dict[str, str] = {}
_COLLAPSED_LOOKUP: Dict[str, str] = {}
_CHILDREN_MAP: Dict[str, List[str]] = {skill: [] for skill in SKILL_GRAPH}

for _canonical, _meta in SKILL_GRAPH.items():
    _CANONICAL_LOOKUP[_canonical.lower()] = _canonical
    _COLLAPSED_LOOKUP[_collapse_key(_canonical)] = _canonical
    for _alias in _meta.get("aliases", []):
        _CANONICAL_LOOKUP[_alias.lower()] = _canonical
        _COLLAPSED_LOOKUP[_collapse_key(_alias)] = _canonical
    for _parent in _meta.get("parents", []):
        if _parent in _CHILDREN_MAP:
            _CHILDREN_MAP[_parent].append(_canonical)


def normalize_skill(skill_name: Optional[str]) -> str:
    """Normalize a skill name or alias to its canonical graph form.

    Examples:
        'k8s' -> 'Kubernetes'
        'postgres' -> 'PostgreSQL'
        'JS' -> 'JavaScript'
        'ReactJS' -> 'React'
    """
    if not skill_name or not str(skill_name).strip():
        return ""
    raw = str(skill_name).strip()
    lower = raw.lower()
    if lower in _CANONICAL_LOOKUP:
        return _CANONICAL_LOOKUP[lower]
    collapsed = _collapse_key(raw)
    if collapsed in _COLLAPSED_LOOKUP:
        return _COLLAPSED_LOOKUP[collapsed]
    return raw


def get_skill_domain(skill_name: Optional[str]) -> Optional[str]:
    """Return the domain category of a skill if present in the taxonomy graph."""
    canonical = normalize_skill(skill_name)
    node = SKILL_GRAPH.get(canonical)
    return node.get("domain") if node else None


def get_parent_skills(skill_name: Optional[str], recursive: bool = True) -> List[str]:
    """Return direct or transitive parent domain skills via breadth-first traversal."""
    canonical = normalize_skill(skill_name)
    if canonical not in SKILL_GRAPH:
        return []

    visited: Set[str] = {canonical}
    queue = deque(SKILL_GRAPH[canonical].get("parents", []))
    parents: List[str] = []

    while queue:
        parent = queue.popleft()
        if parent in visited or parent not in SKILL_GRAPH:
            continue
        visited.add(parent)
        parents.append(parent)
        if recursive:
            queue.extend(SKILL_GRAPH[parent].get("parents", []))

    return parents


def get_child_skills(skill_name: Optional[str], recursive: bool = False) -> List[str]:
    """Return child skills that specialize the given skill node."""
    canonical = normalize_skill(skill_name)
    if canonical not in _CHILDREN_MAP:
        return []

    if not recursive:
        return list(_CHILDREN_MAP[canonical])

    visited: Set[str] = {canonical}
    queue = deque(_CHILDREN_MAP[canonical])
    children: List[str] = []
    while queue:
        child = queue.popleft()
        if child in visited:
            continue
        visited.add(child)
        children.append(child)
        queue.extend(_CHILDREN_MAP.get(child, []))
    return children


def are_equivalent(
    skill_a: Optional[str],
    skill_b: Optional[str],
    include_parent_child: bool = False,
) -> bool:
    """Return True if two skill strings refer to the same canonical skill.

    When include_parent_child=True, also returns True if one skill is an
    ancestor/descendant of the other in the domain graph (e.g. PyTorch -> Deep Learning).
    """
    norm_a = normalize_skill(skill_a)
    norm_b = normalize_skill(skill_b)
    if not norm_a or not norm_b:
        return False
    if norm_a.lower() == norm_b.lower():
        return True

    if include_parent_child:
        parents_a = {p.lower() for p in get_parent_skills(norm_a, recursive=True)}
        parents_b = {p.lower() for p in get_parent_skills(norm_b, recursive=True)}
        if norm_b.lower() in parents_a or norm_a.lower() in parents_b:
            return True

    return False


def expand_related_skills(
    skills: Union[str, Iterable[str], None],
    include_parents: bool = True,
    include_siblings: bool = False,
    include_children: bool = False,
) -> List[str]:
    """Normalize input skills and expand related skills along graph edges.

    Accepts either a single skill string or an iterable of skill strings.
    Returns a deduplicated list of canonical skills preserving deterministic order.
    """
    if skills is None:
        return []
    if isinstance(skills, str):
        raw_list = [skills]
    else:
        raw_list = list(skills)

    expanded: List[str] = []
    seen: Set[str] = set()

    def _add(item: str) -> None:
        norm = normalize_skill(item)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            expanded.append(norm)

    for raw_skill in raw_list:
        canonical = normalize_skill(raw_skill)
        if not canonical:
            continue
        _add(canonical)

        if canonical in SKILL_GRAPH:
            if include_parents:
                for p in get_parent_skills(canonical, recursive=True):
                    _add(p)
            if include_siblings:
                for sib in SKILL_GRAPH[canonical].get("related", []):
                    _add(sib)
            if include_children:
                for ch in get_child_skills(canonical, recursive=False):
                    _add(ch)

    return expanded


def find_domain_matches(
    candidate_skills: Iterable[str],
    required_skills: Iterable[str],
) -> List[Dict[str, str]]:
    """Identify domain-hierarchy equivalences between candidate skills and required JD skills.

    For example, if candidate lists 'PyTorch' and JD requires 'Deep Learning' (missing by exact match),
    identifies the parent-child relationship cleanly.
    """
    cand_canonical = [normalize_skill(s) for s in candidate_skills if normalize_skill(s)]
    cand_lower = {c.lower() for c in cand_canonical}
    matches: List[Dict[str, str]] = []

    for req in required_skills:
        req_norm = normalize_skill(req)
        if not req_norm or req_norm.lower() in cand_lower:
            continue

        matched_via = None
        relationship = None
        for cand in cand_canonical:
            cand_parents = {p.lower() for p in get_parent_skills(cand, recursive=True)}
            if req_norm.lower() in cand_parents:
                matched_via = cand
                relationship = "specializes_parent"
                break
            req_parents = {p.lower() for p in get_parent_skills(req_norm, recursive=True)}
            if cand.lower() in req_parents:
                matched_via = cand
                relationship = "broad_foundation"
                break

        if matched_via and relationship:
            matches.append({
                "required_skill": req_norm,
                "matched_skill": matched_via,
                "relationship": relationship,
            })

    return matches
