# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
##############################################################################

"""IO utilities."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

from contextlib import closing, contextmanager
import hashlib
import logging
import os
import re
import sys
import tempfile

try:
    import cPickle as pickle
    import urllib2
    from urlparse import urlsplit
except ImportError:  # Python 3
    import pickle
    from urllib import request as urllib2
    from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


@contextmanager
def _atomic_writer(file_name):
    """Only publish a checkpoint or download after a complete, closed write."""
    target = os.path.abspath(file_name)
    stream = tempfile.NamedTemporaryFile(
        dir=os.path.dirname(target), delete=False
    )
    try:
        with stream:
            yield stream
        getattr(os, 'replace', os.rename)(stream.name, target)
    finally:
        if os.path.exists(stream.name):
            os.unlink(stream.name)


def save_object(obj, file_name):
    """Save a Python object without truncating a previous checkpoint on error."""
    with _atomic_writer(file_name) as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)


def cache_url(url_or_file, cache_dir):
    """Cache a remote model or return an existing local path unchanged."""
    if isinstance(url_or_file, getattr(os, 'PathLike', ())):
        return url_or_file
    if not re.match(r'^https?://', url_or_file, re.IGNORECASE):
        return url_or_file

    url = urlsplit(url_or_file)
    filename = url.path.rsplit('/', 1)[-1]
    if (not url.hostname or filename in ('', '.', '..') or
            '\\' in filename or os.path.splitdrive(filename)[0]):
        raise ValueError('Expected a URL ending in a model filename')
    # Keep the existing flat cache for ordinary model URLs. Query strings
    # may contain signed parameters and must not appear in local filenames.
    if url.query:
        key = hashlib.sha256(url_or_file.encode('utf-8')).hexdigest()
        cache_dir = os.path.join(cache_dir, key)
    cache_file_path = os.path.join(cache_dir, filename)
    if os.path.isfile(cache_file_path) and os.path.getsize(cache_file_path):
        return cache_file_path

    if cache_dir and not os.path.isdir(cache_dir):
        try:
            os.makedirs(cache_dir)
        except OSError:
            if not os.path.isdir(cache_dir):
                raise

    logger.info('Downloading model to {}'.format(cache_file_path))
    download_url(url_or_file, cache_file_path)
    return cache_file_path


def assert_cache_file_is_ok(url, file_path):
    """Check that cache file has the correct hash."""
    # File is already in the cache, verify that the md5sum matches and
    # return local path
    cache_file_md5sum = _get_file_md5sum(file_path)
    ref_md5sum = _get_reference_md5sum(url)
    if cache_file_md5sum != ref_md5sum:
        raise AssertionError(
            'Cached file {} has md5 {} (expected {}). Remove it to retry.'.
            format(file_path, cache_file_md5sum, ref_md5sum)
        )


def _progress_bar(count, total):
    """Report download progress.
    Credit:
    https://stackoverflow.com/questions/3173320/text-progress-bar-in-the-console/27871113
    """
    bar_len = 60
    filled_len = int(round(bar_len * count / float(total)))

    percents = round(100.0 * count / float(total), 1)
    bar = '=' * filled_len + '-' * (bar_len - filled_len)

    sys.stdout.write(
        '  [{}] {}% of {:.1f}MB file  \r'.
        format(bar, percents, total / 1024 / 1024)
    )
    sys.stdout.flush()
    if count >= total:
        sys.stdout.write('\n')


def download_url(
    url, dst_file_path, chunk_size=8192, progress_hook=_progress_bar
):
    """Download url and write it to dst_file_path.
    Credit:
    https://stackoverflow.com/questions/2028517/python-urllib2-progress-hook
    """
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    bytes_so_far = 0
    with closing(urllib2.urlopen(url)) as response:
        header = response.info().get('Content-Length')
        total_size = int(header) if header is not None else None
        with _atomic_writer(dst_file_path) as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                bytes_so_far += len(chunk)
                if progress_hook and total_size:
                    progress_hook(bytes_so_far, total_size)
            if total_size is not None and bytes_so_far != total_size:
                raise IOError('Download size does not match Content-Length')
            if not bytes_so_far:
                raise IOError('Empty download')
    return bytes_so_far


def _get_file_md5sum(file_name):
    """Compute the legacy model checksum in bounded memory."""
    hash_obj = hashlib.md5()
    with open(file_name, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            hash_obj.update(chunk)
    return hash_obj.hexdigest()


def _get_reference_md5sum(url):
    """By convention the md5 hash for url is stored in url + '.md5sum'."""
    with closing(urllib2.urlopen(url + '.md5sum')) as response:
        fields = response.read().decode('ascii').split()
        if not fields or not re.match(r'^[a-fA-F0-9]{32}$', fields[0]):
            raise ValueError('Invalid reference md5sum')
        return fields[0].lower()
