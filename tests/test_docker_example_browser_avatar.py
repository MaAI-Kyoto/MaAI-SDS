"""Docker の見本の設定は、アバターをブラウザ版（MMDAgent-EX Web）に出す。

コンテナの中からはホストの MMDAgent-EX を起動できないので、既定が MMDAgent-EX のままだと
何もしなければ音もアバターも出ない。ブラウザ版なら、コンテナがページと受け口を用意する。
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from maai_sds.dialog import settings as vds

ROOT = Path(__file__).resolve().parents[1]


def _docker_example() -> dict:
    return json.loads((ROOT / "controller_config.docker.example.json").read_text(encoding="utf-8"))


def _env_example_value(name: str) -> str:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    match = re.search(rf"^{name}=(\S+)", text, re.MULTILINE)
    assert match, name
    return match.group(1)


class DockerExampleBrowserAvatarTests(unittest.TestCase):
    def test_example_shows_the_avatar_in_the_browser(self):
        cfg = _docker_example()
        self.assertTrue(vds.avatar_in_browser(cfg))
        # 音声はブラウザ版にも同じブリッジ経由で届くので、出力先は mmd のまま
        self.assertEqual(cfg.get("audio_output_mode"), "mmd")

    def test_bridge_listens_for_the_browser_from_outside_the_container(self):
        cfg = _docker_example()
        remote = vds.build_remote_plugin_tcp_settings_dict(cfg, running_in_docker=True, log_docker_substitution=False)
        self.assertFalse(remote["tcp_enable_server"])
        self.assertFalse(remote["tcp_enable_client"])
        self.assertEqual(remote["ws_host"], "0.0.0.0")
        self.assertEqual(remote["ws_directory"], vds.AVATAR_BROWSER_WS_DIRECTORY)
        self.assertEqual(remote["ws_port"], vds.avatar_browser_ws_port(cfg))

    def test_ports_match_what_compose_publishes_from_env_example(self):
        cfg = _docker_example()
        self.assertEqual(int(_env_example_value("MMDAGENT_REMOTE_WS_PORT")), vds.avatar_browser_ws_port(cfg))
        self.assertEqual(int(_env_example_value("MMDAGENT_WEB_VIEWER_PORT")), vds.avatar_browser_http_port(cfg))


if __name__ == "__main__":
    unittest.main()
