#!/usr/bin/env python3
"""Tests for pr_impact.py: which fn owns a diff line.

  python3 proofs/test_pr_impact.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr_impact  # noqa: E402

SRC = textwrap.dedent('''\
    use std::fmt;

    /// Doc of a.
    pub fn a(x: u8) -> u8 {
        x + 1
    }

    #[allow(
        clippy::too_many_lines,
        reason = "long"
    )]
    // plain comment
    /* block
       comment */
    #[inline]
    pub fn b() {}

    pub fn c() {
        let v = [1, 2];
        fn nested() {}
        v.len();
    }
    ''').split('\n')


def fns_in(lines):
    return [(n, m[1], False) for n, l in enumerate(lines, 1)
            if (m := re.search(r'\bfn\s+(\w+)', l))]


class Spans(unittest.TestCase):
    def setUp(self):
        self.fns = fns_in(SRC)
        self.ends = pr_impact.ends_of(self.fns, SRC)

    def own(self, line):
        i = pr_impact.owner(self.fns, self.ends, line)
        return None if i is None else self.fns[i][1]

    def test_body_and_closing_brace_belong_to_the_fn(self):
        self.assertEqual(self.own(4), 'a')   # pub fn a
        self.assertEqual(self.own(5), 'a')   # body
        self.assertEqual(self.own(6), 'a')   # closing brace

    def test_lines_above_the_next_fn_belong_to_neither(self):
        # the blank line, multi-line #[allow(..)], comments and #[inline] above b
        for line in range(7, 16):
            self.assertIsNone(self.own(line), f'line {line}: {SRC[line - 1]!r}')
        self.assertEqual(self.own(16), 'b')

    def test_doc_comment_above_the_first_fn_belongs_to_neither(self):
        self.assertIsNone(self.own(3))

    def test_nested_fn_does_not_hide_code_before_it(self):
        self.assertEqual(self.own(19), 'c')  # let v = [1, 2];
        self.assertEqual(self.own(20), 'nested')

    def test_unclosed_bracket_is_not_an_attribute(self):
        lines = ['fn a() {', '    let x = [', '        1]', '    fn b() {}', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 3), 0)

    def test_code_ending_in_a_block_comment_is_kept(self):
        lines = ['fn a() {', '    g(); /* why */', '    fn b() {}', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 0)

    def test_code_between_block_comments_is_kept(self):
        lines = ['fn a() -> u8 {', '    /* before */ let x = 1; /* after */', '    fn b() {}', '    x', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 0)

    def test_code_after_an_attribute_is_kept(self):
        lines = ['fn a() -> u8 {', '    #[allow(unused)] let v = W[0]', '    fn b() {}', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 0)

    def test_code_after_a_nested_fn_belongs_to_the_outer_fn(self):
        self.assertEqual(self.own(21), 'c')  # v.len(); after `fn nested() {}`
        self.assertEqual(self.own(22), 'c')  # c's closing brace

    def test_behavioural_attribute_belongs_to_the_fn_below(self):
        lines = ['fn a() {', '}', '', '#[cfg(feature = "x")]', '#[allow(unused)]', 'fn b() {}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 4), 1)  # #[cfg]: changes which b compiles
        self.assertIsNone(pr_impact.owner(fns, ends, 5))  # a lint attribute, even below the #[cfg]
        self.assertIsNone(pr_impact.owner(fns, ends, 3))

    def test_attribute_with_a_trailing_comment_belongs_to_neither(self):
        lines = ['fn a() {', '}', '#[allow(unused)] // why', '#[doc = "see [x"] /* note */', 'fn b() {}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        for line in (3, 4):
            self.assertIsNone(pr_impact.owner(fns, ends, line), f'line {line}')

    def test_item_after_the_last_fn_belongs_to_neither(self):
        lines = ['pub fn z() {', '    1;', '}', '', '#[allow(dead_code)]', 'mod tests {', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 3), 0)
        for line in (5, 6, 7):
            self.assertIsNone(pr_impact.owner(fns, ends, line), f'line {line}')

    def test_lint_attribute_on_a_nested_fn_belongs_to_neither(self):
        lines = ['fn a() {', '    let x = 1;', '    #[allow(unused)]', '    fn b() {}', '    x;', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertIsNone(pr_impact.owner(fns, ends, 3))
        self.assertEqual(pr_impact.owner(fns, ends, 2), 0)
        self.assertEqual(pr_impact.owner(fns, ends, 5), 0)

    def test_unformatted_fn_ends_before_the_next_fns_lead(self):
        lines = ['fn a() { let x = 1;', 'x; }', '', '/// doc', 'fn b() {}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 0)
        self.assertIsNone(pr_impact.owner(fns, ends, 4))

    def test_bodyless_trait_fns(self):
        lines = ['trait T {', '    fn a(&self);', '    /// doc', '    fn b(', '        &self,', '    ) -> u8;', '}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        self.assertEqual([e[1:3] for e in ends], [(2, 2), (4, 6)])
        self.assertIsNone(pr_impact.owner(fns, ends, 3))

    def spans(self, lines):
        fns = fns_in(lines)
        return fns, pr_impact.ends_of(fns, lines)

    def test_raw_string_in_a_lint_attribute_does_not_hide_a_cfg(self):
        # review #4038: the raw string's `[` and `"` must not be read as code
        lines = ['fn z() {}', '#[cfg(feature = "x")]', '#[doc = r#"The "[" character"#]', 'fn a() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 1)
        self.assertIsNone(pr_impact.owner(fns, ends, 3))

    def test_line_comment_inside_a_multiline_attribute(self):
        lines = ['fn z() {}', '#[cfg( // selected feature', '    feature = "x"', ')]', 'fn a() {}']
        fns, ends = self.spans(lines)
        for line in (2, 3, 4):
            self.assertEqual(pr_impact.owner(fns, ends, line), 1, f'line {line}')

    def test_behavioural_attribute_with_a_trailing_block_comment(self):
        lines = ['fn z() {}', '#[cfg(feature = "x")] /* reason */', 'fn a() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 1)

    def test_brace_inside_a_multiline_string_does_not_end_the_fn(self):
        lines = ['fn a() -> u8 {', '    let _s = "', '}', '";', '    1', '}']
        fns, ends = self.spans(lines)
        for line in (3, 4, 5, 6):
            self.assertEqual(pr_impact.owner(fns, ends, line), 0, f'line {line}')

    def test_brace_inside_a_multiline_raw_string_does_not_end_the_fn(self):
        lines = ['fn a() -> u8 {', '    let _s = r##"', '}"#', '"##;', '    1', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 5), 0)

    def test_fn_inside_a_string_owns_nothing(self):
        lines = ['fn a() -> u8 {', '    let _s = "', 'fn fake() {', '";', '    1', '}']
        fns, ends = self.spans(lines)
        self.assertEqual([f[1] for f in fns], ['a', 'fake'])
        for line in (3, 4, 5):
            self.assertEqual(pr_impact.owner(fns, ends, line), 0, f'line {line}')

    def test_lifetimes_and_char_literals(self):
        lines = ["fn a<'x>(s: &'x str) -> char {", "    let _ = ('{', '\\'', '\\u{7d}');", "    '}'", '}']
        fns, ends = self.spans(lines)
        self.assertEqual(ends[0][1:3], (1, 4))

    def test_blank_line_inside_a_multiline_attribute(self):
        lines = ['fn z() {}', '#[cfg(', '    feature = "x",', '', ')]', 'fn a() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 3), 1)

    def test_inner_attribute_belongs_to_the_enclosing_fn(self):
        lines = ['fn outer() {', '    #![cfg(feature = "x")]', '    fn inner() {}', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 2), 0)

    def test_braces_in_the_signature_are_not_the_body(self):
        lines = ['fn a() -> [u8; { 1 }]', '{', '    [0]', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 3), 0)

    def test_const_generic_braces_are_not_the_body(self):
        lines = ['fn a() -> Foo<{ N }> {', '    Foo', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(ends[0][1:3], (1, 3))

    def test_fn_after_a_block_comment_closes(self):
        lines = ['/* heading', '*/ fn a() -> u8 {', '    1', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 3), 0)

    def test_unformatted_inner_brace_does_not_end_the_fn(self):
        lines = ['fn a() {', 'if x {', 'y();', '}', 'z();', '}', 'fn b() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owner(fns, ends, 5), 0)
        self.assertEqual(pr_impact.owner(fns, ends, 6), 0)

    def test_inner_cfg_of_a_mod_touches_its_fns(self):
        lines = ['mod m {', '    #![cfg(feature = "x")]', '    fn proven() {}', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owners(fns, ends, 2), [0])

    def test_file_level_inner_cfg_touches_every_fn(self):
        lines = ['#![cfg(feature = "x")]', '', 'fn a() {}', 'fn b() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owners(fns, ends, 1), [0, 1])

    def test_cfg_on_an_impl_touches_its_methods(self):
        lines = ['fn z() {}', '#[cfg(feature = "x")]', 'impl<T: Into<u8>> A<{ N }> for B', 'where', '    T: Copy,', '{',
                 '    fn p() {}', '    fn q() {}', '}', 'fn after() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owners(fns, ends, 2), [1, 2])

    def test_lint_attribute_on_an_impl_touches_nothing(self):
        lines = ['#[allow(unused)]', 'impl A {', '    fn p() {}', '}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owners(fns, ends, 1), [])

    def test_attribute_on_a_variant_or_field_touches_no_fn(self):
        lines = ['enum E {', '    #[default]', '    A,', '}', 'struct S {', '    #[cfg(test)]', '    f: u8,', '}',
                 'impl S {', '    fn p() {}', '}']
        fns, ends = self.spans(lines)
        for line in (2, 6):
            self.assertEqual(pr_impact.owners(fns, ends, line), [], f'line {line}')

    def test_cfg_attr_adding_only_cosmetic_attributes_touches_nothing(self):
        lines = ['#[cfg_attr(tarpaulin, skip)]', 'impl A {', '    fn p() {}', '}',
                 '#[cfg_attr(feature = "x", allow(unused), inline)]', 'fn q() {}',
                 '#[cfg_attr(feature = "x", target_feature(enable = "avx2"))]', 'fn r() {}']
        fns, ends = self.spans(lines)
        self.assertEqual(pr_impact.owners(fns, ends, 1), [])
        self.assertEqual(pr_impact.owners(fns, ends, 5), [])
        self.assertEqual(pr_impact.owners(fns, ends, 7), [2])

    def test_standalone_block_comments_belong_to_neither(self):
        lines = ['fn a() {}', '/* one */ /* two */', '/* a', '   b */', 'fn b() {}']
        fns = fns_in(lines)
        ends = pr_impact.ends_of(fns, lines)
        for line in (2, 3, 4):
            self.assertIsNone(pr_impact.owner(fns, ends, line), f'line {line}')


@unittest.skipUnless(shutil.which('git') and shutil.which('tar') and shutil.which('python3'),
                     'needs git, tar and python3')
class Analyse(unittest.TestCase):
    """pr_impact.analyse() on a two-commit repo, with `a` PROVEN."""

    @staticmethod
    def row(fn, bucket, text=''):
        return f'-- RUST graph/src/lib.rs `{fn}` [{bucket}] {text}\ntheorem t : True := trivial\n'

    def rows(self, *rows, mode='w'):
        with open(os.path.join(self.proofs, 'p', 'P.lean'), mode) as f:
            f.writelines(rows)

    BASE = textwrap.dedent('''\
        pub fn a(x: u8) -> u8 {
            x + 1
        }

        pub fn b(x: u8) -> u8 {
            x * 2
        }
        ''')

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.repo = os.path.join(self.dir, 'repo')
        self.proofs = os.path.join(self.dir, 'proofs')
        os.makedirs(os.path.join(self.repo, 'graph', 'src'))
        os.makedirs(os.path.join(self.repo, 'src'))
        os.makedirs(os.path.join(self.proofs, 'p'))
        shutil.copy(os.path.join(pr_impact.HERE, 'coverage.sh'), self.proofs)
        self.rows(self.row('a', 'PROVEN', 'P.a_spec'), self.row('b', 'NOT COVERED'))
        self.git('init', '-q')
        self.write('src/lib.rs', '')
        self.base = self.commit(self.BASE)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def git(self, *args):
        return subprocess.run(['git', '-C', self.repo, '-c', 'user.name=t', '-c', 'user.email=t@t',
                               *args], check=True, capture_output=True, text=True).stdout.strip()

    def write(self, rel, text):
        with open(os.path.join(self.repo, rel), 'w', newline='\n') as f:
            f.write(text)

    def commit(self, text):
        self.write('graph/src/lib.rs', text)
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'c')
        return self.git('rev-parse', 'HEAD')

    def changed(self, text):
        head = self.commit(text)
        res = pr_impact.analyse(self.repo, self.base, head, self.proofs)
        return [c['fn'] for c in res['changed']]

    def test_attribute_above_the_next_fn_changes_nothing(self):
        head = self.BASE.replace('pub fn b', '#[allow(clippy::too_many_lines, reason = "x")]\npub fn b')
        self.assertEqual(self.changed(head), [])

    def test_doc_comment_above_the_next_fn_changes_nothing(self):
        self.assertEqual(self.changed(self.BASE.replace('pub fn b', '/// Doubles.\npub fn b')), [])

    def test_body_edit_is_still_reported(self):
        self.assertEqual(self.changed(self.BASE.replace('x + 1', 'x + 2')), ['a'])

    def test_cfg_above_a_proven_fn_is_reported(self):
        self.assertEqual(self.changed(self.BASE.replace('pub fn a', '#[cfg(feature = "x")]\npub fn a')), ['a'])

    def test_target_feature_above_a_proven_fn_is_reported(self):
        self.assertEqual(self.changed(self.BASE.replace('pub fn a', '#[target_feature(enable = "avx2")]\npub fn a')), ['a'])

    def test_deleted_attribute_above_the_next_fn_changes_nothing(self):
        with_attr = self.BASE.replace('pub fn b', '#[allow(clippy::too_many_lines)]\npub fn b')
        self.base = self.commit(with_attr)
        self.assertEqual(self.changed(self.BASE), [])

    def test_deleted_line_in_a_body_is_reported(self):
        two = self.BASE.replace('    x + 1\n', '    let y = x;\n    y + 1\n')
        self.base = self.commit(two)
        self.assertEqual(self.changed(two.replace('    let y = x;\n', '').replace('y + 1', 'x + 1')), ['a'])

    def test_item_after_the_last_fn_changes_nothing(self):
        base = self.BASE.replace('pub fn b', 'pub fn bb') + '\nmod tests {\n}\n'
        self.rows(self.row('bb', 'PROVEN', 'P.bb_spec'), mode='a')
        self.base = self.commit(base)
        self.assertEqual(self.changed(base.replace('mod tests', '#[allow(dead_code)]\nmod tests')), [])

    def test_cfg_on_an_enclosing_impl_is_reported(self):
        base = 'pub struct S;\n\nimpl S {\n    pub fn a(x: u8) -> u8 {\n        x + 1\n    }\n}\n'
        self.rows(self.row('S::a', 'PROVEN', 'P.a_spec'))
        self.base = self.commit(base)
        self.assertEqual(self.changed(base.replace('impl S', '#[cfg(feature = "x")]\nimpl S')), ['a'])

    def test_same_name_fns_touched_only_on_the_old_side_are_both_reported(self):
        # deleting a file-level #![cfg] touches both `f`s; only the old side has the line
        body = 'pub struct A;\npub struct B;\n\nimpl A {\n    pub fn f() {}\n}\n\nimpl B {\n    pub fn f() {}\n}\n'
        self.rows(self.row('A::f', 'PROVEN', 'P.a_f'), self.row('B::f', 'PROVEN', 'P.b_f'))
        self.base = self.commit('#![cfg(feature = "x")]\n\n' + body)
        head = self.commit(body)
        res = pr_impact.analyse(self.repo, self.base, head, self.proofs)
        self.assertEqual(sorted(r['lean'] for c in res['changed'] for r in c['rows']), ['P.a_f', 'P.b_f'])

    AB = ('pub struct A;\npub struct B;\n\nimpl A {\n    pub fn f() -> u8 {\n        1\n    }\n}\n\n'
          'impl B {\n    pub fn f() -> u8 {\n        2\n    }\n}\n')

    def test_same_name_fns_keep_their_own_rows(self):
        self.rows(self.row('A::f', 'PROVEN', 'P.a_f'), self.row('B::f', 'PROVEN', 'P.b_f'))
        self.base = self.commit(self.AB)
        # lines are inserted above too: no row holds a line number
        head = self.commit('// moved\n' * 40 + self.AB.replace('2', '3'))
        res = pr_impact.analyse(self.repo, self.base, head, self.proofs)
        self.assertEqual([r['lean'] for c in res['changed'] for r in c['rows']], ['P.b_f'])
        self.assertEqual((res['added'], res['removed']), ([], []))

    def test_removed_impl_fn_reports_only_its_row(self):
        self.rows(self.row('A::f', 'PROVEN', 'P.a_f'), self.row('B::f', 'PROVEN', 'P.b_f'))
        self.base = self.commit(self.AB)
        head = self.commit(self.AB.split('impl B')[0])
        res = pr_impact.analyse(self.repo, self.base, head, self.proofs)
        self.assertEqual([r['lean'] for c in res['removed'] for r in c['rows']], ['P.b_f'])

    def test_type_arguments_tell_impls_apart(self):
        gen = self.AB.replace('impl A', 'impl M<bool>').replace('impl B', 'impl<T> M<Vec<T>>')
        self.rows(self.row('M<bool>::f', 'PROVEN', 'P.bool_f'), self.row('M<Vec<T>>::f', 'PROVEN', 'P.vec_f'))
        self.base = self.commit(gen)
        head = self.commit(gen.replace('1', '9'))
        res = pr_impact.analyse(self.repo, self.base, head, self.proofs)
        self.assertEqual([r['lean'] for c in res['changed'] for r in c['rows']], ['P.bool_f'])

    def test_new_fn_is_added_unless_it_is_an_extern_declaration(self):
        head = self.commit(self.BASE + '\npub fn c() {}\n\nunsafe extern "C" {\n    pub fn GrB_x(a: u8) -> u8;\n}\n')
        res = pr_impact.analyse(self.repo, self.base, head, self.proofs)
        self.assertEqual([a['fn'] for a in res['added']], ['c'])

    def test_proven_fn_made_test_only_is_reported(self):
        self.assertEqual(self.changed(self.BASE.replace('pub fn a', '#[cfg(test)]\npub fn a')), ['a'])

    def test_pure_rename_reports_the_rows_left_at_the_old_path(self):
        self.git('mv', 'graph/src/lib.rs', 'graph/src/lib2.rs')
        self.git('commit', '-q', '-m', 'mv')
        res = pr_impact.analyse(self.repo, self.base, self.git('rev-parse', 'HEAD'), self.proofs)
        self.assertEqual(res['changed'], [])
        self.assertEqual([(r['file'], r['fn']) for r in res['removed']], [('graph/src/lib.rs', 'a'), ('graph/src/lib.rs', 'b')])

    def test_renamed_file_body_edit_is_reported(self):
        self.git('mv', 'graph/src/lib.rs', 'graph/src/lib2.rs')
        self.write('graph/src/lib2.rs', self.BASE.replace('x + 1', 'x + 2'))
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'mv')
        res = pr_impact.analyse(self.repo, self.base, self.git('rev-parse', 'HEAD'), self.proofs)
        self.assertEqual([(c['file'], c['fn']) for c in res['changed']], [('graph/src/lib2.rs', 'a')])


if __name__ == '__main__':
    unittest.main()
