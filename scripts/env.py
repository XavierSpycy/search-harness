import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
ENV = ROOT / ".env"
EXAMPLE = ROOT / ".env.example"


def _parse_line(line: str) -> str:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return stripped
    key, _ = stripped.split("=", 1)
    return f"{key.strip()}="


def to_example(env_path: Path = ENV, example_path: Path = EXAMPLE) -> Path:
    if not env_path.exists():
        raise FileNotFoundError(f"{env_path} 不存在")
    lines = env_path.read_text(encoding="utf-8").splitlines()
    example_path.write_text(
        "\n".join(_parse_line(line) for line in lines) + "\n",
        encoding="utf-8",
    )
    return example_path


def from_example(example_path: Path = EXAMPLE, env_path: Path = ENV) -> Path:
    if env_path.exists():
        raise FileExistsError(f"{env_path} 已存在，拒绝覆盖（保护真实密钥）")
    if not example_path.exists():
        raise FileNotFoundError(f"{example_path} 不存在")
    shutil.copyfile(example_path, env_path)
    return env_path


def main():
    parser = argparse.ArgumentParser(description=".env 与 .env.example 互转")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("to-example", help=".env -> .env.example（值清空，可安全提交）")
    sub.add_parser("from-example", help=".env.example -> .env（新机器初始化）")
    args = parser.parse_args()

    if args.command == "to-example":
        to_example()
        print(f"已生成 {EXAMPLE.name}（值已清空，请 review 后提交）")
    else:
        from_example()
        print(f"已生成 {ENV.name}（从 example 复制，请填入真实密钥）")


if __name__ == "__main__":
    main()
