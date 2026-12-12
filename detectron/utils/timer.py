# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
##############################################################################
#
# Based on:
# --------------------------------------------------------
# Fast R-CNN
# Copyright (c) 2015 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ross Girshick
# --------------------------------------------------------

"""Timing related functions."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import time

# Python 2 has no monotonic clock in the standard library.
_clock = getattr(time, 'monotonic', time.time)


class Timer(object):
    """A simple timer."""

    def __init__(self):
        self.reset()

    def tic(self):
        self.start_time = _clock()

    def toc(self, average=True):
        if self.start_time is None:
            raise RuntimeError('Call tic() before each toc()')
        self.diff = max(0., _clock() - self.start_time)
        self.start_time = None
        self.total_time += self.diff
        self.calls += 1
        self.average_time = self.total_time / self.calls
        if average:
            return self.average_time
        else:
            return self.diff

    def reset(self):
        self.total_time = 0.
        self.calls = 0
        self.start_time = None
        self.diff = 0.
        self.average_time = 0.
