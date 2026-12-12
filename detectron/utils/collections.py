# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
##############################################################################

"""A simple attribute dictionary used for representing configuration options."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals


class AttrDict(dict):

    IMMUTABLE = '__immutable__'

    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__[AttrDict.IMMUTABLE] = False

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__[name]
        elif name in self:
            return self[name]
        else:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        if not self.__dict__[AttrDict.IMMUTABLE]:
            if name in self.__dict__:
                self.__dict__[name] = value
            else:
                self[name] = value
        else:
            raise AttributeError(
                'Cannot set "{}" on an immutable AttrDict'.format(name)
            )

    def immutable(self, is_immutable):
        """Guard attribute assignment on all reachable AttrDicts.

        Plain containers may hold shared or cyclic configuration sections.
        The containers themselves retain their usual mutation semantics.
        """
        pending = [self]
        seen = set()
        while pending:
            item = pending.pop()
            if not isinstance(item, (dict, list, tuple)) or id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(item, AttrDict):
                item.__dict__[AttrDict.IMMUTABLE] = is_immutable
                pending.extend(item.__dict__.values())
            pending.extend(item.values() if isinstance(item, dict) else item)

    def is_immutable(self):
        return self.__dict__[AttrDict.IMMUTABLE]
