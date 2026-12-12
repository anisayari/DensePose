"""Configuration containers, independent of the model runtime."""
from __future__ import absolute_import, division, print_function, unicode_literals

import copy
import pickle
import unittest

from detectron.utils.collections import AttrDict


class AttrDictTests(unittest.TestCase):
    def test_shared_sections_and_cycles_freeze_and_thaw(self):
        leaf = AttrDict(label='before')
        root = AttrDict(rows=[{'pair': (leaf, leaf)}])
        root.parent = root
        root.rows.append(root.rows)
        root.immutable(True)
        self.assertTrue(root.is_immutable())
        self.assertTrue(leaf.is_immutable())
        with self.assertRaises(AttributeError) as error:
            leaf.label = 'private value'
        self.assertNotIn('private value', str(error.exception))
        self.assertEqual(leaf.label, 'before')
        root.immutable(False)
        leaf.label = 'after'
        self.assertEqual(root.rows[0]['pair'][1].label, 'after')

    def test_nested_state_survives_copy_and_local_round_trip(self):
        source = AttrDict(section=AttrDict(size=2))
        source.immutable(True)
        for clone in (copy.deepcopy(source), pickle.loads(pickle.dumps(source))):
            self.assertTrue(clone.is_immutable())
            with self.assertRaises(AttributeError):
                clone.section.size = 0
            clone.immutable(False)
            clone.section.size = 3
            self.assertEqual(source.section.size, 2)
            self.assertTrue(source.section.is_immutable())

    def test_deep_containers_do_not_use_the_python_call_stack(self):
        leaf = AttrDict()
        root = AttrDict()
        section = leaf
        for _ in range(1500):
            section = [section]
        root.section = section
        root.immutable(True)
        self.assertTrue(leaf.is_immutable())
        root.immutable(False)
        self.assertFalse(leaf.is_immutable())


if __name__ == '__main__':
    unittest.main()
