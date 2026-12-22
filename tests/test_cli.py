import json
from tiny_inference.__main__ import main


def test_cli_runs_end_to_end(capsys):
    assert main(["--prompt", "the shelf ", "--max-new-tokens", "8"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["generated_token_ids"]) == 8
    assert payload["vocab_size"] == 416
    assert "untrained" in payload["note"]
