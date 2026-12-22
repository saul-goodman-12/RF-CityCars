"""Build a standalone offline browser demonstration from completed local results."""
import base64
import json
from pathlib import Path

from .protocol import DIR
from .records import collect


def safe_json(payload: dict) -> str:
    """Embed JSON as inert data in a script element."""
    return json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")


def render(data: dict, figures: Path) -> str:
    """Embed only figure outputs, never uncropped source images or model files."""
    keys=["bands_GT","bands_C","bands_D"]
    for case in data["cases"]:
        if case not in ("lower","higher","equal"):
            raise ValueError("Unknown example")
        keys.extend(case+"_"+k for k in ("GT","B","C","D"))
    embedded={}
    for k in keys:
        png=(figures/(k+".png")).read_bytes()
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Bad local data figure")
        embedded[k]="data:image/png;base64,"+base64.b64encode(png).decode("ascii")
    template=Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    return template.replace("$$PAYLOAD$$",safe_json({"data":data,"pictures":embedded}))


def main() -> None:
    """Write an offline demo for local inspection, not for inclusion in the code archive."""
    dst=DIR/"实验结果与离线演示.html"
    page=render(collect(),DIR/"figures")
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(page,encoding="utf-8")
    tmp.replace(dst)
    print(dst)


if __name__=="__main__":
    main()

