"""대표 그림을 요약과 한 메시지(image 블록)로 게시한다. 따로 올리면 순서가 어긋난다."""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.workspace import Workspace  # noqa: E402

SUMMARY = json.dumps({"Prior Approaches": "기존", "Core Contribution": "기여"})


def _workspace():
    return Workspace({
        "service_type": "slack", "workspace": "test-workspace", "allowed_channel": "#test",
        "allowed_channel_id": "C0", "slack_token": "xoxb-test", "fields": [],
    })


class TestFigureInline(unittest.TestCase):
    def setUp(self):
        self.ws = _workspace()
        self.ws._update_old_paper_set = lambda info: None
        fd, self.png = tempfile.mkstemp(suffix=".png")
        os.write(fd, b"png")
        os.close(fd)

    def tearDown(self):
        os.unlink(self.png)

    def _threads(self, figure):
        info = "Paper (https://arxiv.org/abs/2611.00001)"
        return [{"thread_title": "New uploads", "thread_contents": [{
            "paper_info": info, "paper_url": "https://arxiv.org/abs/2611.00001", "field": "cs.CL",
            "message_content": "text", "message_blocks": self.ws.prepare_slack_blocks(info, "", SUMMARY),
            "figure": figure,
        }]}]

    def _send(self, client, figure):
        with patch("api.workspace.WebClient", return_value=client), \
                patch("api.workspace.load_store", return_value={}), \
                patch("api.workspace.save_store"), patch("api.workspace.add_posted"), \
                patch("api.workspace.asyncio.sleep", new=lambda s, _real=asyncio.sleep: _real(0)):
            asyncio.run(self.ws._send_slack_messages(self._threads(figure)))

    def test_figure_goes_in_same_message_after_retry(self):
        client = MagicMock()
        client.files_upload_v2.return_value = {"file": {"id": "F1"}}
        ok = {"ts": "2"}
        client.chat_postMessage.side_effect = [{"ts": "1"}, Exception("invalid_blocks"), ok]
        self._send(client, {"path": self.png, "label": "Figure 1", "description": "구조도"})
        # 업로드는 채널에 공유하지 않는다(공유하면 따로 메시지가 생긴다)
        self.assertNotIn("channel", client.files_upload_v2.call_args.kwargs)
        reply = client.chat_postMessage.call_args_list[-1].kwargs
        self.assertEqual(reply["thread_ts"], "1")
        self.assertEqual(reply["blocks"][-2], {"type": "image", "slack_file": {"id": "F1"}, "alt_text": "Figure 1"})
        self.assertIn("구조도", reply["blocks"][-1]["elements"][0]["text"])
        self.assertEqual(client.files_upload_v2.call_count, 1)

    def test_falls_back_to_separate_upload_when_blocks_keep_failing(self):
        client = MagicMock()
        client.files_upload_v2.return_value = {"file": {"id": "F1"}}
        client.chat_postMessage.side_effect = [{"ts": "1"}] + [Exception("invalid_blocks")] * 6 + [{"ts": "2"}]
        self._send(client, {"path": self.png, "label": "Figure 1", "description": "구조도"})
        last = client.chat_postMessage.call_args_list[-1].kwargs
        self.assertNotIn("slack_file", json.dumps(last.get("blocks", [])))
        # 예전 방식으로 스레드에 따로 올린다
        self.assertEqual(client.files_upload_v2.call_args.kwargs.get("thread_ts"), "1")

    def test_no_figure_posts_summary_only(self):
        client = MagicMock()
        client.chat_postMessage.side_effect = [{"ts": "1"}, {"ts": "2"}]
        self._send(client, None)
        client.files_upload_v2.assert_not_called()
        self.assertEqual(client.chat_postMessage.call_count, 2)


if __name__ == "__main__":
    unittest.main()
