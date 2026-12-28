"""Cloud-free boundary tests. No camera, credentials or robot required."""
import io
import json
import unittest
import urllib.error
from dataclasses import replace
from unittest.mock import MagicMock, patch
from PIL import Image
from .qwen_review import Config, Context, ReviewError, review, _NoRedirect


class QwenReviewTests(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        Image.new('RGB', (64, 128), 'gray').save(buffer, format='JPEG')
        self.jpeg = buffer.getvalue()
        self.cfg = Config(True, 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                          'qwen3-vl-plus', 'test-only-placeholder')
        self.ctx = Context('frame-1', 'target-1', 'version-1', 'depth', 1)
        self.net = patch('sec_person.qwen_review.urllib.request.build_opener').start()
        self.addCleanup(patch.stopall)
        self.opener = self.net.return_value
        self.response = self.opener.open.return_value.__enter__.return_value
        self.respond()

    def respond(self, verdict='consistent', reason='衣着可见特征一致', finish='stop'):
        self.response.read.return_value = json.dumps({'choices': [{
            'finish_reason': finish, 'message': {'content': json.dumps(
                {'verdict': verdict, 'reason': reason})}}]}).encode()

    def call(self, **changes):
        args = dict(config=self.cfg, references=[self.jpeg]*3,
                    candidate=self.jpeg, context=self.ctx)
        args.update(changes)
        return review(**args)

    def test_default_disabled_no_network(self):
        with self.assertRaises(ReviewError):
            self.call(config=Config())
        self.net.assert_not_called()

    def test_environment_requires_explicit_enable_and_own_key(self):
        with patch.dict('os.environ', {'DASHSCOPE_API_KEY': 'unrelated-key'}, clear=True):
            cfg = Config.from_env()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.api_key, '')

    def test_invalid_endpoints_no_network(self):
        for url in ['http://dashscope.aliyuncs.com/compatible-mode/v1',
                    'https://dashscope.aliyuncs.com.evil.test/compatible-mode/v1',
                    'https://example.aliyuncs.com/compatible-mode/v1',
                    'https://user@dashscope.aliyuncs.com/compatible-mode/v1',
                    'https://dashscope.aliyuncs.com:443/compatible-mode/v1',
                    'https://dashscope.aliyuncs.com/compatible-mode/v1?key=x',
                    'https://dashscope.aliyuncs.com/api/v1',
                    'https://dashscope.aliyuncs.com/compatible-mode/v1#x']:
            with self.subTest(url=url), self.assertRaises(ReviewError):
                self.call(config=replace(self.cfg, base_url=url))
        self.net.assert_not_called()

    def test_workspace_endpoint(self):
        cfg = replace(self.cfg, base_url='https://test-space.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/')
        self.assertEqual(cfg.endpoint(), cfg.base_url + 'chat/completions')

    def test_missing_invalid_model_or_key(self):
        for changes in ({'api_key': ''}, {'api_key': 'bad\nkey'}, {'model': ''},
                        {'model': 'bad model'}, {'timeout': 0}, {'timeout': 31}):
            with self.subTest(changes=changes), self.assertRaises(ReviewError):
                self.call(config=replace(self.cfg, **changes))
        self.net.assert_not_called()

    def test_context_required(self):
        for changes in ({'frame_id': ''}, {'target_revision': ''}, {'source': 'other'},
                        {'detection_id': True}, {'detection_id': -1}):
            with self.subTest(changes=changes), self.assertRaises(ReviewError):
                self.call(context=replace(self.ctx, **changes))
        self.net.assert_not_called()

    def test_image_validation(self):
        for data in (b'', b'not jpeg', b'x' * (1024*1024+1)):
            with self.assertRaises(ReviewError):
                self.call(candidate=data)
        self.net.assert_not_called()

    def test_gallery_bound(self):
        for references in ([], [self.jpeg]*4):
            with self.assertRaises(ReviewError):
                self.call(references=references)
        self.net.assert_not_called()

    def test_protocol_and_advisory_only(self):
        result = self.call()
        req = self.opener.open.call_args.args[0]
        payload = json.loads(req.data)
        content = payload['messages'][0]['content']
        self.assertEqual(sum(x['type'] == 'image_url' for x in content), 4)
        self.assertEqual(payload['model'], 'qwen3-vl-plus')
        self.assertFalse(payload['stream'])
        self.assertFalse(payload['enable_thinking'])
        self.assertEqual(req.get_header('Authorization'), 'Bearer test-only-placeholder')
        self.assertTrue(result['advisory_only'])
        self.assertFalse(result['executable'])
        self.assertNotIn('target_detection_id', result)
        self.assertEqual(result['context'], vars(self.ctx))
        self.assertNotIn(self.cfg.api_key, json.dumps(result))
        self.assertNotIn(self.cfg.api_key, repr(self.cfg))
        self.opener.open.assert_called_once()

    def test_all_advisory_verdicts(self):
        for verdict in ('consistent', 'inconsistent', 'uncertain'):
            self.respond(verdict)
            result = self.call()
            self.assertEqual(result['verdict'], verdict)
            self.assertFalse(result['executable'])

    def test_non_schema_reply_rejected(self):
        for raw in (b'not json', b'{}', b'x'*32769,
                    json.dumps({'choices': [{'finish_reason': 'stop', 'message': {
                        'content': '{"verdict":"consistent","reason":"ok","move":true}'}}]}).encode()):
            self.response.read.return_value = raw
            with self.assertRaises(ReviewError):
                self.call()

    def test_bad_verdict_and_reason(self):
        for verdict, reason in [('matched', 'yes'), ('consistent', ''), ('consistent', 'x'*401)]:
            self.respond(verdict, reason)
            with self.assertRaises(ReviewError):
                self.call()

    def test_truncated_reply_not_accepted(self):
        self.respond(finish='length')
        with self.assertRaises(ReviewError):
            self.call()

    def test_http_errors_sanitized_no_retry(self):
        for code in (401, 403, 429, 500, 302):
            self.opener.open.reset_mock()
            self.opener.open.side_effect = urllib.error.HTTPError(
                'https://example.test', code, self.cfg.api_key, {}, None)
            with self.assertRaises(ReviewError) as caught:
                self.call()
            self.assertNotIn(self.cfg.api_key, str(caught.exception))
            self.opener.open.assert_called_once()

    def test_network_timeout_sanitized(self):
        self.opener.open.side_effect = TimeoutError(self.cfg.api_key)
        with self.assertRaises(ReviewError) as caught:
            self.call()
        self.assertNotIn(self.cfg.api_key, str(caught.exception))
        self.opener.open.assert_called_once()

    def test_no_cross_host_redirect(self):
        self.assertIsNone(_NoRedirect().redirect_request(None, None, 302, '', {},
                                                       'https://other.test'))


if __name__ == '__main__':
    unittest.main()
