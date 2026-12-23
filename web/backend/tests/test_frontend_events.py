"""Production server diagnostics have fixed categories and bounded cadence."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.mark.parametrize("mode", ["production", "development"])
def test_console_event_policy(mode: str) -> None:
    script = """
        import { register } from "./instrumentation.ts";
        process.env.NODE_ENV=process.argv[1];
        process.env.NEXT_RUNTIME="nodejs";
        let time=0;
        Object.defineProperty(globalThis, "performance", {value: {now:()=>time}});
        const seen=[];
        console.error=(...args)=>seen.push(args);
        console.warn=(...args)=>seen.push(args);
        register();
        register();
        const offline=Object.assign(new Error("sample"),{code:"ECONNREFUSED"});
        for(let i=0;i<100;i+=1) console.error("sample",offline);
        console.warn("sample");
        time=300000;
        console.error("sample",offline);
        console.error(Object.assign(new Error("sample"),{code:"ENOSPC"}));
        console.error("sample", {code:"sample"});
        process.stdout.write(JSON.stringify(seen));
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, mode],
        capture_output=True,
        text=True,
        cwd=_FRONTEND,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0
    events = json.loads(result.stdout)
    if mode == "development":
        assert len(events) == 104 and "sample" in result.stdout
        return
    assert len(events) == 5
    assert all(len(entry) == 1 for entry in events)
    assert "sample" not in result.stdout
    assert "UPSTREAM" in events[0][0]
    assert "99" in events[2][0]
    assert "STORAGE" in events[3][0]
