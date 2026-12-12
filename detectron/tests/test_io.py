# -*- coding: utf-8 -*-
"""Model I/O regressions. All HTTP responses are in memory."""
from __future__ import absolute_import, division, print_function, unicode_literals

import hashlib
import io
import os
import shutil
import tempfile
import unittest

from detectron.utils import io as model_io


class Response(io.BytesIO):
    def __init__(self, content, length=None):
        io.BytesIO.__init__(self, content)
        self.headers = {} if length is None else {'Content-Length': str(length)}

    def info(self):
        return self.headers


class ModelIOTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.target = os.path.join(self.root, 'model.pkl')
        self.addCleanup(shutil.rmtree, self.root)
        self.addCleanup(setattr, model_io.urllib2, 'urlopen', model_io.urllib2.urlopen)
        self.url = 'https://models.invalid/model.pkl'

    @unittest.skipUnless(hasattr(os, 'PathLike'), 'requires the filesystem path protocol')
    def test_local_path_objects_need_no_network_or_cache_directory(self):
        from pathlib import Path
        target = Path(self.root) / 'données.pkl'
        model_io.urllib2.urlopen = lambda url: self.fail('unexpected download')
        model_io.save_object([1, 2], target)
        self.assertIs(model_io.cache_url(target, None), target)
        self.assertEqual(model_io._get_file_md5sum(target),
                         hashlib.md5(target.read_bytes()).hexdigest())

    def test_failed_local_save_preserves_previous_data(self):
        model_io.save_object([1, 2], self.target)
        with open(self.target, 'rb') as stream:
            before = stream.read()

        class Broken(object):
            def __reduce__(self):
                raise ValueError('serialization interrupted')

        with self.assertRaises(ValueError):
            model_io.save_object([0, Broken()], self.target)
        with open(self.target, 'rb') as stream:
            self.assertEqual(stream.read(), before)
        self.assertEqual(os.listdir(self.root), ['model.pkl'])

    def test_partial_download_never_replaces_checkpoint(self):
        model_io.save_object([1, 2], self.target)
        for response in (Response(b'short', 100), Response(b'')):
            model_io.urllib2.urlopen = lambda url: response
            with self.assertRaises(IOError):
                model_io.download_url(self.url, self.target, progress_hook=None)
            self.assertTrue(response.closed)
            with open(self.target, 'rb') as stream:
                self.assertEqual(model_io.pickle.load(stream), [1, 2])
            self.assertEqual(os.listdir(self.root), ['model.pkl'])

    def test_no_content_length_and_binary_checksum(self):
        content = b'\x00\xff\r\n' * 300000
        response = Response(content)
        model_io.urllib2.urlopen = lambda url: response
        self.assertEqual(model_io.cache_url(self.url, self.root), self.target)
        self.assertTrue(response.closed)
        self.assertEqual(model_io._get_file_md5sum(self.target), hashlib.md5(content).hexdigest())
        # A second read must use the cache, even with no working connection.
        model_io.urllib2.urlopen = lambda url: self.fail('unexpected download')
        self.assertEqual(model_io.cache_url(self.url, self.root), self.target)

    def test_checksum_file_and_mismatch(self):
        with open(self.target, 'wb') as stream:
            stream.write(b'abc')
        digest = hashlib.md5(b'abc').hexdigest().encode('ascii')
        model_io.urllib2.urlopen = lambda url: Response(digest + b'  weights.pkl')
        model_io.assert_cache_file_is_ok(self.url, self.target)
        model_io.urllib2.urlopen = lambda url: Response(b'0' * 32)
        with self.assertRaises(AssertionError):
            model_io.assert_cache_file_is_ok(self.url, self.target)

    def test_progress_hook_failure_cleans_up(self):
        response = Response(b'abc', 3)
        model_io.urllib2.urlopen = lambda url: response

        def interrupt(count, total):
            self.assertEqual((count, total), (1, 3))
            raise RuntimeError()

        with self.assertRaises(RuntimeError):
            model_io.download_url(self.url, self.target, 1, interrupt)
        self.assertTrue(response.closed)
        self.assertEqual(os.listdir(self.root), [])

    def test_local_and_parameterized_paths(self):
        self.assertEqual(model_io.cache_url(self.target, self.root), self.target)
        model_io.urllib2.urlopen = lambda url: Response(b'abc')
        path = model_io.cache_url(self.url + '?revision=1', self.root)
        self.assertNotIn('revision', path)
        self.assertEqual(os.path.basename(path), 'model.pkl')
        self.assertNotEqual(path, model_io.cache_url(self.url + '?revision=2', self.root))
        for suffix in ('', '.', '..'):
            with self.assertRaises(ValueError):
                model_io.cache_url('https://models.invalid/' + suffix, self.root)


if __name__ == '__main__':
    unittest.main()
