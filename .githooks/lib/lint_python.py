#!/usr/bin/env python3
"""Deterministic pre-commit checker for Python OOP/composition rules (standard library only).

Checks Python OOP/composition rules with Python's AST (pure structural analysis, no LLM):

    PY101  Rule 1: module-level free functions other than `main`
    PY201  Rule 2: implementation inheritance outside allowed bases / interfaces / exceptions
    PY301  Rule 3: non-exempt class owns more than max_instance_attributes `self.<attr>` attributes
    PY302  Rule 3: untyped `dict` bag stored on `self.context/state/data/options` to bypass the limit
    PY401  Rule 4: helper/utility class names or leading-underscore private class names
    PY402  Rule 4: nested classes (except direct `Config`/`Meta`) or classes inside functions
    PY403  Rule 4: utility bags made only of @staticmethod/@classmethod methods
    PY501  Rule 5: package directory names containing underscores
    PY601  Rule 6: relative imports
    PY602  Rule 6: imports wrapped in try/except blocks
    PY603  Rule 6: imports inside functions, methods or class bodies

Usage:
    .githooks/lib/lint_python.py                        # check repo .py files (working tree)
    .githooks/lib/lint_python.py --staged               # check staged .py blobs from the git index
    .githooks/lib/lint_python.py path/to/file.py ...    # check specific working-tree files
"""

from __future__ import annotations

import argparse
import ast
import builtins
import fnmatch
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired, run

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "python-rules.toml"
TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
IMPORT_NODES = (ast.Import, ast.ImportFrom)

PROTOCOL_BASES = frozenset({"typing.Protocol", "typing_extensions.Protocol"})
ABC_BASES = frozenset({"abc.ABC"})
DATA_BASES = frozenset({
    "typing.NamedTuple", "typing_extensions.NamedTuple",
    "typing.TypedDict", "typing_extensions.TypedDict",
    "enum.Enum", "enum.IntEnum", "enum.StrEnum", "enum.Flag", "enum.IntFlag",
})
DATA_RAW_NAMES = frozenset({"NamedTuple", "TypedDict", "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"})
DATACLASS_DECORATOR_NAMES = frozenset({"dataclass", "dataclasses.dataclass"})
BAG_ATTRIBUTE_NAMES = frozenset({"context", "state", "data", "options"})
BAG_TEMPLATES = frozenset({"dict", "typing.Dict", "Dict"})
BAG_VALUES = frozenset({"Any", "typing.Any", "object"})
BANNED_CLASS_NAMES = frozenset({
    "helper", "helpers", "util", "utils", "utility", "utilities",
    "support", "common", "misc", "miscellaneous", "tools",
})
ALLOWED_NESTED_NAMES = frozenset({"Config", "Meta"})
BUILTIN_EXCEPTION_NAMES = frozenset(
    name
    for name, obj in vars(builtins).items()
    if isinstance(obj, type) and issubclass(obj, BaseException)
) | {"BaseException"}
DEFAULT_ALLOWED_BASES = [
    "torch.nn.Module",
    "monai.transforms.Transform",
    "diffusers.ModelMixin",
    "pydantic.BaseModel",
    "unittest.TestCase",
]
DEFAULT_EXCLUDED_DIRS = [
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__",
    "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache",
]


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    code: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.code} {self.message}"


@dataclass
class PythonRulesConfig:
    max_instance_attributes: int = 10
    allowed_bases: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOWED_BASES))
    exempt_attribute_bases: list[str] = field(default_factory=lambda: ["pydantic.BaseModel"])
    excluded_dirs: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDED_DIRS))
    exclude: list[str] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: Path) -> PythonRulesConfig:
        if not path.is_file():
            return cls()
        with path.open("rb") as fh:
            data = tomllib.load(fh).get("checks", {})
        defaults = cls()
        return cls(
            max_instance_attributes=int(data.get("max_instance_attributes", defaults.max_instance_attributes)),
            allowed_bases=list(data["allowed_bases"]) if "allowed_bases" in data else defaults.allowed_bases,
            exempt_attribute_bases=(
                list(data["exempt_attribute_bases"])
                if "exempt_attribute_bases" in data
                else defaults.exempt_attribute_bases
            ),
            excluded_dirs=list(data["excluded_dirs"]) if "excluded_dirs" in data else defaults.excluded_dirs,
            exclude=list(data["exclude"]) if "exclude" in data else defaults.exclude,
        )

    def is_excluded(self, rel_path: str) -> bool:
        normalized = rel_path.replace("\\", "/").removeprefix("./")
        return any(fnmatch.fnmatch(normalized, pattern) for pattern in self.exclude)

    def is_excluded_dir(self, rel_dir: str) -> bool:
        parts = [part for part in rel_dir.replace("\\", "/").split("/") if part]
        return any(part.startswith(".") or part in self.excluded_dirs for part in parts)

    def matches_base(self, value: str, patterns: list[str]) -> bool:
        return any(fnmatch.fnmatch(value, pattern) for pattern in patterns)


@dataclass
class ModuleInfo:
    path: str
    tree: ast.Module
    aliases: dict[str, str]

    @classmethod
    def build(cls, path: str, source: str) -> ModuleInfo:
        tree = ast.parse(source, filename=path)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if not isinstance(node, IMPORT_NODES):
                continue
            cursor = parents.get(node)
            in_scope = False
            while cursor is not None:
                if isinstance(cursor, SCOPE_NODES):
                    in_scope = True
                    break
                cursor = parents.get(cursor)
            if in_scope:
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        aliases[alias.asname] = alias.name
                    else:
                        top = alias.name.split(".")[0]
                        aliases[top] = top
            elif node.level == 0 and node.module:
                for alias in node.names:
                    if alias.name != "*":
                        aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        return cls(path=path, tree=tree, aliases=aliases)

    def resolve(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{self.resolve(node.value)}.{node.attr}"
        if isinstance(node, ast.Subscript):
            return self.resolve(node.value)
        return ast.unparse(node)

    def module_dotted_name(self) -> str:
        dotted = self.path.replace("\\", "/").removesuffix(".py").replace("/", ".")
        return dotted.removesuffix(".__init__")


class ProjectIndex:
    def __init__(self) -> None:
        self.modules: dict[str, ModuleInfo] = {}
        self.by_name: dict[str, list[tuple[str, ast.ClassDef]]] = {}
        self.by_module: dict[str, dict[str, ast.ClassDef]] = {}
        self.interface_cache: dict[tuple[str, str], bool] = {}
        self.exception_cache: dict[tuple[str, str], bool] = {}

    def add_module(self, module: ModuleInfo) -> None:
        self.modules[module.path] = module
        classes = {n.name: n for n in module.tree.body if isinstance(n, ast.ClassDef)}
        self.by_module[module.path] = classes
        for name, cls in classes.items():
            self.by_name.setdefault(name, []).append((module.path, cls))

    def find_local_class(self, from_path: str, dotted: str) -> tuple[str, ast.ClassDef] | None:
        if "." not in dotted:
            local = self.by_module.get(from_path, {})
            if dotted in local:
                return from_path, local[dotted]
            candidates = self.by_name.get(dotted, [])
            return candidates[0] if len(candidates) == 1 else None
        module_part, class_name = dotted.rsplit(".", 1)
        for mod_path, cls in self.by_name.get(class_name, []):
            info = self.modules.get(mod_path)
            if info is not None:
                own_dotted = info.module_dotted_name()
                if own_dotted == module_part or own_dotted.endswith(f".{module_part}"):
                    return mod_path, cls
        return None

    def is_interface_class(self, mod_path: str, cls: ast.ClassDef, visiting: frozenset[str]) -> bool:
        key = (mod_path, cls.name)
        if key in self.interface_cache:
            return self.interface_cache[key]
        if key in visiting or not cls.bases:
            return False
        module = self.modules[mod_path]
        next_visiting = visiting | {key}
        for base_node in cls.bases:
            raw = ast.unparse(base_node)
            canonical = module.resolve(base_node)
            if canonical in PROTOCOL_BASES or canonical in ABC_BASES or raw in {"Protocol", "ABC"}:
                continue
            target = self.find_local_class(mod_path, canonical)
            if target is None or not self.is_interface_class(target[0], target[1], next_visiting):
                self.interface_cache[key] = False
                return False
        self.interface_cache[key] = True
        return True

    def is_interface_base(self, from_path: str, canonical: str, raw: str) -> bool:
        if canonical in PROTOCOL_BASES or canonical in ABC_BASES or raw in {"Protocol", "ABC"}:
            return True
        target = self.find_local_class(from_path, canonical)
        if target is None:
            return False
        return self.is_interface_class(target[0], target[1], frozenset())

    def is_exception_type(self, mod_path: str, canonical: str, raw: str, visiting: frozenset[str] = frozenset()) -> bool:
        lookup = canonical.removeprefix("builtins.")
        if lookup in BUILTIN_EXCEPTION_NAMES or raw in BUILTIN_EXCEPTION_NAMES:
            return True
        target = self.find_local_class(mod_path, canonical)
        if target is None or target in visiting:
            return False
        t_mod_path, t_cls = target
        key = (t_mod_path, t_cls.name)
        if key in self.exception_cache:
            return self.exception_cache[key]
        module = self.modules[t_mod_path]
        next_visiting = visiting | {target}
        result = False
        for base_node in t_cls.bases:
            b_canon = module.resolve(base_node)
            b_raw = ast.unparse(base_node)
            if self.is_exception_type(t_mod_path, b_canon, b_raw, next_visiting):
                result = True
                break
        self.exception_cache[key] = result
        return result


class ModuleChecker:
    def __init__(self, module: ModuleInfo, config: PythonRulesConfig, index: ProjectIndex) -> None:
        self.module = module
        self.config = config
        self.index = index
        self.parents: dict[ast.AST, ast.AST] = {
            child: node for node in ast.walk(module.tree) for child in ast.iter_child_nodes(node)
        }
        self.violations: list[Violation] = []

    def add(self, node: ast.AST, code: str, message: str) -> None:
        self.violations.append(
            Violation(self.module.path, getattr(node, "lineno", 1), code, message)
        )

    def has_ancestor(self, node: ast.AST, node_types: tuple[type, ...]) -> bool:
        cursor = self.parents.get(node)
        while cursor is not None:
            if isinstance(cursor, node_types):
                return True
            cursor = self.parents.get(cursor)
        return False

    def run(self) -> list[Violation]:
        self.check_functions()
        self.check_imports()
        for cls in (n for n in ast.walk(self.module.tree) if isinstance(n, ast.ClassDef)):
            self.check_class_shape(cls)
            self.check_inheritance(cls)
            self.check_attributes(cls)
        return self.violations

    def check_functions(self) -> None:
        for node in self.module.tree.body:
            targets: list[ast.expr] = []
            value: ast.AST | None = None
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
                value = node.value
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
                value = node.value
            if isinstance(value, ast.Lambda):
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                label = names[0] if names else "<lambda>"
                self.add(
                    node,
                    "PY101",
                    f'module-level lambda "{label}" assigned to a variable is a free function; '
                    "encapsulate logic in object methods",
                )
        for node in ast.walk(self.module.tree):
            if not isinstance(node, DEF_NODES):
                continue
            if node.name == "main":
                continue
            if not self.has_ancestor(node, (ast.ClassDef,)) and not self.has_ancestor(node, FUNCTION_NODES):
                self.add(
                    node,
                    "PY101",
                    f'module-level free function "{node.name}" is not allowed; '
                    "encapsulate logic in object methods (only `main` is allowed)",
                )

    def check_imports(self) -> None:
        for node in ast.walk(self.module.tree):
            if not isinstance(node, IMPORT_NODES):
                continue
            if isinstance(node, ast.ImportFrom) and node.level and node.level > 0:
                self.add(node, "PY601", "relative imports are forbidden; use absolute imports")
            elif self.has_ancestor(node, TRY_NODES):
                self.add(node, "PY602", "import wrapped in a try/except block; install required packages explicitly")
            elif self.has_ancestor(node, SCOPE_NODES):
                self.add(node, "PY603", "import inside a function, method or class body; move imports to module top level")

    def decorator_names(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> set[str]:
        names: set[str] = set()
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            names.add(self.module.resolve(target))
            names.add(ast.unparse(target))
        return names

    def check_class_shape(self, cls: ast.ClassDef) -> None:
        name = cls.name
        lowered = name.lower()
        stripped = name.lstrip("_").lower()
        if name.startswith("_"):
            self.add(cls, "PY401", f'private class name "{name}" (leading underscore) is forbidden')
        elif lowered in BANNED_CLASS_NAMES or stripped in BANNED_CLASS_NAMES or any(
            name.endswith(suffix) and len(name) > len(suffix)
            for suffix in (
                "Helper", "Helpers", "Util", "Utils", "Utility", "Utilities",
                "Support", "Common", "Misc", "Miscellaneous", "Tools",
            )
        ):
            self.add(cls, "PY401", f'generic helper/utility class name "{name}" does not model a domain concept')

        if self.has_ancestor(cls, FUNCTION_NODES):
            self.add(cls, "PY402", f'class "{name}" is defined inside a function/method; define it at module level')
        else:
            parent = self.parents.get(cls)
            if isinstance(parent, ast.ClassDef) and name not in ALLOWED_NESTED_NAMES:
                self.add(cls, "PY402", f'nested class "{name}" hides implementation details; define it at module level')

        methods = [n for n in cls.body if isinstance(n, DEF_NODES)]
        if methods and not cls.bases:
            if all(
                self.decorator_names(m) & {"staticmethod", "classmethod"} for m in methods
            ):
                self.add(
                    cls,
                    "PY403",
                    f'class "{name}" contains only static/class methods and models a utility bag, not an object',
                )

    def is_allowed_base(self, canonical: str, raw: str) -> bool:
        if self.index.is_interface_base(self.module.path, canonical, raw):
            return True
        if canonical in DATA_BASES or raw in DATA_RAW_NAMES:
            return True
        if self.index.is_exception_type(self.module.path, canonical, raw):
            return True
        return self.config.matches_base(canonical, self.config.allowed_bases)

    def check_inheritance(self, cls: ast.ClassDef) -> None:
        for base_node in cls.bases:
            canonical = self.module.resolve(base_node)
            raw = ast.unparse(base_node)
            if not self.is_allowed_base(canonical, raw):
                self.add(
                    cls,
                    "PY201",
                    f'class "{cls.name}" inherits implementation from "{raw}" ({canonical}); '
                    "use typing.Protocol or abc.ABC interfaces and composition, "
                    "or add framework-required bases to allowed_bases in python-rules.toml",
                )

    def is_exempt_data_class(self, cls: ast.ClassDef) -> bool:
        for dec in self.decorator_names(cls):
            if dec in DATACLASS_DECORATOR_NAMES:
                return True
        for base_node in cls.bases:
            canonical = self.module.resolve(base_node)
            raw = ast.unparse(base_node)
            if canonical in DATA_BASES or raw in DATA_RAW_NAMES:
                return True
            if self.config.matches_base(canonical, self.config.exempt_attribute_bases):
                return True
        return False

    def method_owner_name(self, method: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
        if "staticmethod" in self.decorator_names(method):
            return None
        positional = [*method.args.posonlyargs, *method.args.args]
        if positional and positional[0].arg != "cls":
            return positional[0].arg
        return "self"

    def is_bag_dict_value(self, value: ast.AST | None, annotation: ast.AST | None) -> bool:
        if isinstance(value, ast.Dict):
            return True
        if isinstance(value, ast.Call) and self.module.resolve(value.func) == "dict":
            return True
        if annotation is None:
            return False
        if isinstance(annotation, ast.Name) and annotation.id == "dict":
            return True
        if isinstance(annotation, ast.Subscript):
            container = self.module.resolve(annotation.value)
            if container in BAG_TEMPLATES and isinstance(annotation.slice, ast.Tuple):
                last = annotation.slice.elts[-1]
                last_name = self.module.resolve(last) if isinstance(last, ast.Name) else ast.unparse(last)
                return last_name in BAG_VALUES
        return False

    def collect_instance_attrs(self, cls: ast.ClassDef) -> tuple[set[str], list[tuple[ast.AST, str]]]:
        instance_attrs: set[str] = set()
        bag_nodes: list[tuple[ast.AST, str]] = []
        for method in (n for n in cls.body if isinstance(n, DEF_NODES)):
            owner = self.method_owner_name(method)
            if owner is None:
                continue
            for node in ast.walk(method):
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                    value: ast.AST | None = node.value
                    annotation: ast.AST | None = None
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                    value = node.value
                    annotation = node.annotation
                else:
                    continue
                for target in targets:
                    if not isinstance(target, ast.Attribute) or not isinstance(target.ctx, ast.Store):
                        continue
                    if not isinstance(target.value, ast.Name) or target.value.id != owner:
                        continue
                    instance_attrs.add(target.attr)
                    if target.attr.lstrip("_") in BAG_ATTRIBUTE_NAMES and self.is_bag_dict_value(value, annotation):
                        bag_nodes.append((target, target.attr))
        for stmt in cls.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__slots__" for t in stmt.targets
            ):
                if isinstance(stmt.value, (ast.Tuple, ast.List)):
                    for elt in stmt.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            instance_attrs.add(elt.value)
        return instance_attrs, bag_nodes

    def check_attributes(self, cls: ast.ClassDef) -> None:
        instance_attrs, bag_nodes = self.collect_instance_attrs(cls)
        limit = self.config.max_instance_attributes
        if not self.is_exempt_data_class(cls) and len(instance_attrs) > limit:
            attrs_preview = ", ".join(sorted(instance_attrs))
            self.add(
                cls,
                "PY301",
                f'class "{cls.name}" owns {len(instance_attrs)} instance attributes '
                f"(limit {limit}: {attrs_preview}); split into cohesive collaborators and inject them",
            )
        for attr in sorted({a for _, a in bag_nodes}):
            node = next(n for n, a in bag_nodes if a == attr)
            self.add(
                node,
                "PY302",
                f'unstructured dict state bag "self.{attr}" bypasses the instance-attribute limit; '
                "use a typed collaborator or domain object",
            )


class PythonRulesEngine:
    def __init__(self, config: PythonRulesConfig, root: Path = ROOT) -> None:
        self.config = config
        self.root = root

    def git(self, *args: str) -> CompletedProcess[str]:
        try:
            return run(["git", *args], cwd=self.root, text=True, capture_output=True, timeout=30)
        except (OSError, TimeoutExpired) as exc:
            return CompletedProcess(["git", *args], 1, "", str(exc))

    def read_index_blobs(self, rel_paths: list[str]) -> dict[str, str]:
        if not rel_paths:
            return {}
        ls = self.git("ls-files", "--stage", "-z")
        if ls.returncode != 0:
            return {}
        wanted = set(rel_paths)
        oid_by_path: dict[str, str] = {}
        for entry in ls.stdout.split("\0"):
            if not entry or "\t" not in entry:
                continue
            meta, path = entry.split("\t", 1)
            if path not in wanted:
                continue
            fields = meta.split()
            if len(fields) != 3 or fields[2] != "0":
                continue
            oid_by_path[path] = fields[1]
        ordered = [p for p in rel_paths if p in oid_by_path]
        if not ordered:
            return {}
        oids = [oid_by_path[p] for p in ordered]
        payload = "".join(f"{oid}\n" for oid in oids).encode("ascii")
        try:
            result = run(
                ["git", "cat-file", "--batch"],
                cwd=self.root,
                input=payload,
                capture_output=True,
                timeout=60,
            )
        except (OSError, TimeoutExpired):
            return {}
        if result.returncode != 0:
            return {}
        out: dict[str, str] = {}
        data = result.stdout
        pos = 0
        for rel, oid in zip(ordered, oids):
            nl = data.find(b"\n", pos)
            if nl == -1:
                return {}
            parts = data[pos:nl].split()
            pos = nl + 1
            if len(parts) != 3 or parts[0].decode("ascii", errors="replace") != oid or parts[1] != b"blob":
                return {}
            try:
                size = int(parts[2])
            except ValueError:
                return {}
            content = data[pos:pos + size]
            if len(content) != size:
                return {}
            pos += size + 1
            try:
                out[rel] = content.decode("utf-8")
            except UnicodeDecodeError:
                continue
        return out

    def repo_rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def tracked_paths(self, staged: bool) -> list[str]:
        args = ("ls-files", "--cached", "-z", "--", "*.py") if staged else (
            "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"
        )
        result = self.git(*args)
        if result.returncode == 0:
            raw = [e for e in result.stdout.split("\0") if e]
        else:
            raw = [
                self.repo_rel(p)
                for p in self.root.rglob("*.py")
                if not self.config.is_excluded_dir(p.relative_to(self.root).parent.as_posix())
            ]
        return sorted({p for p in raw if not self.config.is_excluded(p)})

    def default_paths(self, staged: bool) -> list[str]:
        if not staged:
            return self.tracked_paths(False)
        result = self.git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z", "--", "*.py")
        entries = result.stdout.split("\0") if result.returncode == 0 else []
        return sorted({e for e in entries if e and not self.config.is_excluded(e)})

    def read_paths(self, rel_paths: list[str], staged: bool) -> dict[str, str]:
        if not rel_paths:
            return {}
        if staged:
            return self.read_index_blobs(rel_paths)
        found: dict[str, str] = {}
        for rel in rel_paths:
            full = self.root / rel
            if not full.is_file():
                continue
            try:
                found[rel] = full.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
        return found

    def check_package_dirs(self, paths: list[str]) -> list[Violation]:
        bad_dirs: dict[str, None] = {}
        for rel_path in paths:
            parts = Path(rel_path).parts[:-1]
            for i in range(1, len(parts) + 1):
                rel_dir = "/".join(parts[:i])
                if self.config.is_excluded_dir(rel_dir) or self.config.is_excluded(rel_dir + "/*"):
                    continue
                if "_" in parts[i - 1]:
                    bad_dirs[rel_dir] = None
        return [
            Violation(
                d + "/",
                1,
                "PY501",
                f'package directory name "{Path(d).name}" contains an underscore; '
                "use nested packages (e.g. xxx/yyy instead of xxx_yyy)",
            )
            for d in sorted(bad_dirs)
        ]

    def check_sources(self, sources: dict[str, str], context: dict[str, str], package_paths: list[str]) -> list[Violation]:
        index = ProjectIndex()
        for path, source in sorted(context.items()):
            try:
                index.add_module(ModuleInfo.build(path, source))
            except SyntaxError:
                continue
        violations: list[Violation] = []
        for path in sorted(sources):
            if path not in index.modules:
                try:
                    index.add_module(ModuleInfo.build(path, sources[path]))
                except SyntaxError as exc:
                    violations.append(Violation(path, exc.lineno or 1, "PY000", f"syntax error: {exc.msg}"))
                    continue
            module = index.modules.get(path)
            if module is None:
                continue
            violations.extend(ModuleChecker(module, self.config, index).run())
        violations.extend(self.check_package_dirs(package_paths))
        unique = {(v.path, v.line, v.code, v.message): v for v in violations}
        return [unique[k] for k in sorted(unique)]

    def lint_sources(
        self,
        sources: dict[str, str],
        package_paths: list[str] | None = None,
    ) -> list[Violation]:
        return self.check_sources(sources, dict(sources), package_paths if package_paths is not None else list(sources))

    def run_cli(self, paths: list[str], staged: bool) -> int:
        rel_paths = sorted({
            (self.repo_rel(Path(p)) if Path(p).is_absolute() else p) for p in paths
        }) if paths else self.default_paths(staged)
        rel_paths = [p for p in rel_paths if not self.config.is_excluded(p)]
        scope = "staged" if staged else "Python"
        if not rel_paths:
            print(f"python-rules lint: OK (0 {scope} files)")
            return 0

        sources = self.read_paths(rel_paths, staged)
        missing = [rel for rel in rel_paths if rel not in sources]
        if missing:
            for rel in missing:
                print(f"lint-python: cannot read {rel}", file=sys.stderr)
            return 2

        others = [rel for rel in self.tracked_paths(staged) if rel not in sources]
        context = {**self.read_paths(others, staged), **sources}
        violations = self.check_sources(sources, context, list(sources))
        if not violations:
            print(f"python-rules lint: OK ({len(sources)} {scope} files)")
            return 0
        for v in violations:
            print(f"ERROR: {v.format()}", file=sys.stderr)
        print(f"python-rules lint: {len(violations)} violation(s)", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic Python OOP/composition rules checker.")
    parser.add_argument("files", nargs="*", help="Python files to check (default: repo or staged files)")
    parser.add_argument("--staged", action="store_true", help="check staged blobs from the git index")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to python-rules.toml")
    parser.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    config = PythonRulesConfig.from_file(Path(args.config))
    return PythonRulesEngine(config, root=Path(args.root)).run_cli(args.files, args.staged)


if __name__ == "__main__":
    sys.exit(main())
