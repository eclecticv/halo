"""Regression coverage for actual corpus embedding API request limits."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parent / "evidence"))
import corpus


class EmbeddingRequestLimits(unittest.TestCase):
    def test_response_index_controls_observation_assignment(self):
        class Response:
            def json(self):
                return {"data": [{"index": 1, "embedding": [20.0]},
                                 {"index": 0, "embedding": [10.0]}], "usage": {}}

        with patch.object(corpus, "cache_get", return_value=None), patch.object(corpus, "cache_put"), \
             patch.object(corpus, "secret", return_value="unit-test-not-a-credential"), \
             patch.object(corpus, "spend"), patch("httpx.post", return_value=Response()):
            result = corpus.embed(["first observation", "second observation"])
        self.assertEqual(result, [[10.0], [20.0]])

    def test_malformed_response_indices_never_write_cache(self):
        for indices in ((0, 0), (0,), (0, 2)):
            with self.subTest(indices=indices):
                class Response:
                    def json(self):
                        return {"data": [{"index": i, "embedding": [1.0]} for i in indices], "usage": {}}

                with patch.object(corpus, "cache_get", return_value=None), patch.object(corpus, "cache_put") as store, \
                     patch.object(corpus, "secret", return_value="unit-test-not-a-credential"), \
                     patch.object(corpus, "spend"), patch("httpx.post", return_value=Response()):
                    with self.assertRaises(ValueError):
                        corpus.embed(["first observation", "second observation"])
                store.assert_not_called()

    def test_multilingual_observation_is_clipped_in_tokens_not_characters(self):
        encoder = tiktoken.encoding_for_model("text-embedding-3-small")
        text = "生日快乐🌍" * 1100
        self.assertGreater(len(encoder.encode(text[:6000])), 8192)
        requests = []

        def post(url, *, headers, json, timeout):
            requests.append(json)
            class Response:
                def json(self):
                    return {"data": [{"index": index, "embedding": [float(index), 1.0]}
                                     for index in range(len(json["input"]))], "usage": {"total_tokens": 1}}
            return Response()

        with patch.object(corpus, "cache_get", return_value=None), patch.object(corpus, "cache_put"), \
             patch.object(corpus, "secret", return_value="unit-test-not-a-credential"), \
             patch.object(corpus, "spend"), patch("httpx.post", side_effect=post):
            vectors = corpus.embed([text] * 33)
        self.assertEqual(len(vectors), 33)
        self.assertTrue(requests)
        for request in requests:
            self.assertLessEqual(len(request["input"]), 32)
            for value in request["input"]:
                tokens = encoder.encode(value) if isinstance(value, str) else value
                self.assertLessEqual(len(tokens), 8192)
                self.assertTrue(all(isinstance(token, int) for token in tokens))
        first = requests[0]["input"][0]
        self.assertEqual(first, encoder.encode(text[:6000], disallowed_special=())[:8192])


if __name__ == "__main__":
    unittest.main()
