#!/usr/bin/env python3
"""Tests for claims.py: the claim-tag check and the stated-but-not-proved report,
run through lean_ci.sh and coverage.sh on a throwaway project.

  python3 proofs/test_claims.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import claims  # noqa: E402

# proof_apply.py's reading of gates.md: which results `/proofs apply` may commit.
proof_apply = claims.load_source(os.path.join(HERE, 'proof_apply.py'), 'proof_apply')

CLAIMS_MD = textwrap.dedent('''\
    # demo claims

    - Module: `graph/src/demo/`
    - Lean: `proofs/demo/Demo.lean`

    ## Claims

    ### DM-1

    Adding zero changes nothing.

    Needs: proved on a code model

    Checked by: proved on a code model (`add_zero'`)

    ### DM-2

    Doubling a number is adding it to itself.

    Needs: proved on a code model

    Checked by: not yet

    ### DM-3

    A lookup is as fast as the C engine's.

    Needs: benchmarked

    Checked by: not yet

    ## Assumptions

    - None.
    ''')

DEMO_LEAN = textwrap.dedent('''\
    namespace Demo

    /-- DM-1: adding zero changes nothing. -/
    def DM1 (f : Nat → Nat → Nat) : Prop :=  -- CLAIM: DM-1
      ∀ n, f n 0 = n

    theorem add_zero' : DM1 Nat.add := by  -- CLAIM: DM-1
      intro n; rfl

    /-- DM-2: doubling a number is adding it to itself. -/
    def DM2 (d : Nat → Nat) : Prop :=  -- CLAIM: DM-2
      ∀ n, d n = n + n

    theorem helper (n : Nat) : n + 0 = n := rfl

    end Demo
    ''')


class ParseClaims(unittest.TestCase):
    def test_entries_fields_and_statement(self):
        entries, errors = claims.parse_claims(CLAIMS_MD, 'demo/CLAIMS.md')
        self.assertEqual(errors, [])
        self.assertEqual(sorted(entries), ['DM-1', 'DM-2', 'DM-3'])
        e = entries['DM-2']
        self.assertEqual(e.statement, 'Doubling a number is adding it to itself.')
        self.assertEqual(e.fields, {'Needs': 'proved on a code model', 'Checked by': 'not yet'})
        self.assertFalse(e.withdrawn)

    def test_headings_in_a_fence_and_outside_claims_are_not_entries(self):
        md = '## Claims\n\n### AB-1\n\n```\n### AB-2\n```\n\nText.\n\n## Assumptions\n\n### Not-a-claim\n'
        entries, errors = claims.parse_claims(md, 'x')
        self.assertEqual((sorted(entries), errors), (['AB-1'], []))
        self.assertIn('### AB-2', entries['AB-1'].body)

    def test_bare_heading_is_an_error(self):
        errors = claims.parse_claims('## Claims\n\n###\n\nA.\n\n### AB-1\n\nB.\n', 'x')[1]
        self.assertEqual(len(errors), 1)
        self.assertIn('x:3: heading `###` under `## Claims` is not a claim ID', errors[0])

    def test_bad_heading_and_duplicate_id_are_errors(self):
        md = '## Claims\n\n### AB-1\n\nA.\n\n### AB-1\n\nB.\n\n### AB-1 insert\n\nC.\n'
        errors = claims.parse_claims(md, 'x')[1]
        self.assertEqual(len(errors), 2)
        self.assertIn('second entry', errors[0])
        self.assertIn('not a claim ID', errors[1])

    def test_withdrawn_and_wrapped_field(self):
        md = '## Claims\n\n### AB-1\n\nWithdrawn: #12 (wrong)\n\n### AB-2\n\nB.\n\nChecked by: tested (t1);\n  benchmarked (b)\n'
        entries = claims.parse_claims(md, 'x')[0]
        self.assertTrue(entries['AB-1'].withdrawn)
        self.assertEqual(entries['AB-2'].fields['Checked by'], 'tested (t1); benchmarked (b)')
        self.assertEqual(entries['AB-2'].statement, 'B.')


class Tags(unittest.TestCase):
    def tags(self, text):
        found, errors = claims.tagged(text, 'p/X.lean')
        return [(cid, kind, name) for cid, kind, name, _, _ in found], errors

    def test_def_and_theorem_lines(self):
        found, errors = self.tags(DEMO_LEAN)
        self.assertEqual(errors, [])
        self.assertEqual(found, [('DM-1', 'def', 'Demo.DM1'), ('DM-1', 'theorem', 'Demo.add_zero\''),
                                 ('DM-2', 'def', 'Demo.DM2')])

    def test_a_def_text_holds_its_docstring_and_body_a_theorem_only_its_statement(self):
        found = {(cid, kind): lean for cid, kind, _, lean, _ in claims.tagged(DEMO_LEAN, 'p/X.lean')[0]}
        self.assertIn('/-- DM-1: adding zero changes nothing. -/', found[('DM-1', 'def')])
        self.assertIn('∀ n, f n 0 = n', found[('DM-1', 'def')])
        self.assertEqual(found[('DM-1', 'theorem')], ': DM1 Nat.add')

    def test_several_ids_on_one_line(self):
        found, _ = self.tags('theorem t : True := trivial  -- CLAIM: AB-1, AB-3\n')
        self.assertEqual([f[0] for f in found], ['AB-1', 'AB-3'])

    def test_tag_off_a_declaration_line_is_an_error(self):
        _, errors = self.tags('-- CLAIM: AB-1\ntheorem t : True := by\n  trivial  -- CLAIM: AB-2\n')
        self.assertEqual(len(errors), 2)
        self.assertTrue(all('not at the end of a def' in e for e in errors))

    def test_malformed_id_is_an_error(self):
        _, errors = self.tags('theorem t : True := trivial  -- CLAIM: ab-1\n')
        self.assertIn('does not name claim IDs', errors[0])

    def test_misspelt_tag_on_a_declaration_line_is_an_error_and_prose_is_not(self):
        _, errors = self.tags('theorem t : True := trivial  -- Claim: AB-1\n'
                              'theorem u : True := trivial  -- CLAIM : AB-2\n'
                              'theorem v : True := trivial  -- CLAIMS: AB-3\n'
                              'theorem w : True := trivial  --- CLAIM: AB-4\n'
                              'theorem x : True := by  -- claim: the key step is induction\n  trivial\n'
                              '-- Claim: AB-5 is a note, not a tag\n')
        self.assertEqual([e.split(': ', 1)[0] for e in errors], ['p/X.lean:1', 'p/X.lean:2', 'p/X.lean:3', 'p/X.lean:4'])
        self.assertTrue(all('write the tag exactly as' in e for e in errors))

    def test_docstring_still_counts_with_a_comment_or_attribute_between(self):
        text = '/-- AB-1: the claim. -/\n-- a note\n@[simp] noncomputable def AB1 : Prop := True  -- CLAIM: AB-1\n'
        self.assertIn('/-- AB-1: the claim. -/', claims.tagged(text, 'p/X.lean')[0][0][3])

    def test_def_text_stops_at_a_notation_line(self):
        text = 'def AB1 : Prop := True  -- CLAIM: AB-1\nlocal notation "x" => 1\n'
        self.assertNotIn('notation', claims.tagged(text, 'p/X.lean')[0][0][3])

    def test_def_text_stops_at_macro_rules_and_alias(self):
        for cmd in ('macro_rules | `(x) => `(1)', 'alias foo := bar', 'elab "e" : term => pure default'):
            text = f'def AB1 : Prop := True  -- CLAIM: AB-1\n{cmd}\n'
            self.assertEqual(claims.tagged(text, 'p/X.lean')[0][0][3], 'def AB1 : Prop := True', cmd)

    def text_of(self, text):
        return claims.tagged(text, 'p/X.lean')[0][0][3]

    def test_no_docstring_is_taken_from_a_declaration_further_up(self):
        for above in ('@[simp] theorem a : True := trivial\n/-- doc of xs -/\ndef xs : List Nat := [1, 2]\n',
                      '/-- doc of t -/\ntheorem t (h : True) : True := by simp [h]\n'):
            self.assertNotIn('doc of', self.text_of(above + 'def AB1 : Prop := True  -- CLAIM: AB-1\n'))

    def test_docstring_is_found_past_a_comment_quoting_one_and_keeps_nested_comments(self):
        text = ('/-- AB-1: the claim /- an aside -/ in full. -/\n-- old: /-- AB-1: stale -/\n'
                'def AB1 : Prop := True  -- CLAIM: AB-1\n')
        self.assertIn('/-- AB-1: the claim /- an aside -/ in full. -/', self.text_of(text))
        self.assertNotIn('stale', self.text_of(text))

    def test_tag_text_in_a_string_or_docstring_is_not_a_tag(self):
        found, errors = self.tags('/-- write `-- CLAIM: AB-1` -/\ntheorem t : True := trivial\n'
                                  'def s := "-- CLAIM: AB-2"\n')
        self.assertEqual((found, errors), ([], []))


@unittest.skipUnless(shutil.which('git') and shutil.which('bash'), 'needs git and bash')
class Check(unittest.TestCase):
    """lean_ci.sh --no-build --base <base> on a repo whose base commit holds proofs/demo."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.repo = os.path.join(self.dir, 'repo')
        for script in ('lean_ci.sh', 'claims.py', 'lean_decls.py', 'coverage.sh'):
            with open(os.path.join(HERE, script), encoding='utf-8') as f:
                self.write(f'proofs/{script}', f.read())
        self.write('proofs/demo/lakefile.toml', 'name = "demo"\n')
        self.write('proofs/demo/CLAIMS.md', CLAIMS_MD)
        self.write('proofs/demo/Demo.lean', DEMO_LEAN)
        self.git('init', '-q')
        self.base = self.commit()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def git(self, *args):
        return subprocess.run(['git', '-C', self.repo, '-c', 'user.name=t', '-c', 'user.email=t@t',
                               '-c', 'commit.gpgSign=false', *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def write(self, rel, text):
        path = os.path.join(self.repo, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)

    def edit(self, rel, old, new):
        path = os.path.join(self.repo, rel)
        with open(path, encoding='utf-8') as f:
            text = f.read()
        self.assertIn(old, text)
        self.write(rel, text.replace(old, new, 1))

    def commit(self):
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'c')
        return self.git('rev-parse', 'HEAD')

    def lean_ci(self, *args, base=True):
        cmd = ['bash', os.path.join(self.repo, 'proofs', 'lean_ci.sh'), '--no-build']
        if base:
            cmd += ['--base', self.base]
        r = subprocess.run(cmd + list(args), capture_output=True, text=True, env={**os.environ, 'GITHUB_STEP_SUMMARY': ''})
        return r.returncode, r.stdout + r.stderr

    def passes(self):
        rc, out = self.lean_ci()
        self.assertEqual(rc, 0, out)
        self.assertIn('claims ok', out)
        return out

    def fails(self, *expected):
        rc, out = self.lean_ci()
        self.assertEqual(rc, 1, out)
        self.assertIn('CLAIMS OUT OF STEP', out)
        self.assertIn('failing: demo:claims', out)
        for e in expected:
            self.assertIn(e, out)
        return out

    # The five cases of #4094.
    def test_statement_changed_without_its_entry_fails(self):
        self.edit('proofs/demo/Demo.lean', ': DM1 Nat.add', ': DM1 (fun a b => a + b)')
        self.fails("DM-1: its Lean text changed (statement of theorem Demo.add_zero' changed), but its entry")

    def test_entry_changed_without_its_statement_fails(self):
        self.edit('proofs/demo/CLAIMS.md', 'Adding zero changes nothing.', 'Adding zero leaves a number as it is.')
        self.fails('DM-1: its entry (demo/CLAIMS.md:8) changed, but none of its tagged Lean text did')

    def test_statement_and_entry_changed_together_pass(self):
        self.edit('proofs/demo/Demo.lean', ': DM1 Nat.add', ': DM1 (fun a b => a + b)')
        self.edit('proofs/demo/CLAIMS.md', 'Adding zero changes nothing.', 'Adding zero to a sum changes nothing.')
        self.passes()

    def test_untagged_theorem_changed_is_unaffected(self):
        self.edit('proofs/demo/Demo.lean', '(n : Nat) : n + 0 = n', '(n : Nat) : 0 + n = n')
        out = self.passes()
        self.assertNotIn('DM-', out.split('claims ok')[1].split('Not proved')[0])

    def test_claim_with_no_theorem_is_reported_and_passes(self):
        out = self.passes()
        self.assertIn('1 of 3 claims proved. Not proved:', out)
        self.assertIn('DM-2: stated in Lean (Demo.DM2). Needs: proved on a code model; Checked by: not yet', out)
        self.assertIn('DM-3: Needs: benchmarked; Checked by: not yet', out)

    def test_claim_needing_a_proof_with_no_definition_is_reported_as_not_stated(self):
        self.edit('proofs/demo/CLAIMS.md', 'Needs: benchmarked', 'Needs: proved on a code model')
        self.assertIn('DM-3: not stated in Lean. Needs: proved on a code model; Checked by: not yet', self.passes())

    # Definitions.
    def test_def_body_changed_without_its_entry_fails(self):
        self.edit('proofs/demo/Demo.lean', 'd n = n + n', 'd n = 2 * n')
        self.fails('DM-2: its Lean text changed (text of def Demo.DM2 changed)')

    def test_rewording_entry_and_docstring_together_passes(self):
        self.edit('proofs/demo/Demo.lean', 'DM-2: doubling a number is adding it to itself.',
                  'DM-2: twice a number is the number plus itself.')
        self.edit('proofs/demo/CLAIMS.md', 'Doubling a number is adding it to itself.',
                  'Twice a number is the number plus itself.')
        self.passes()

    def test_docstring_alone_changed_without_its_entry_fails(self):
        self.edit('proofs/demo/Demo.lean', 'DM-2: doubling a number', 'DM-2: twice a number')
        self.fails('DM-2: its Lean text changed (text of def Demo.DM2 changed)')

    def test_proof_only_edit_of_a_tagged_theorem_passes(self):
        self.edit('proofs/demo/Demo.lean', '  intro n; rfl', '  intro n\n  rfl')
        self.passes()

    def test_trailing_slash_on_the_project_name_finds_its_tags(self):
        rc, out = self.lean_ci('demo/')
        self.assertEqual(rc, 0, out)
        self.assertIn('1 of 3 claims proved', out)

    def test_no_claims_flag_skips_the_check(self):
        self.edit('proofs/demo/Demo.lean', 'theorem helper (n : Nat) : n + 0 = n := rfl',
                  'theorem helper (n : Nat) : n + 0 = n := rfl  -- CLAIM: DM-9')
        self.assertEqual(self.lean_ci(base=False)[0], 1)
        rc, out = self.lean_ci('--no-claims', base=False)
        self.assertEqual(rc, 0, out)
        self.assertNotIn('claim', out.lower())

    # What the reverse rule leaves alone.
    def test_checked_by_or_needs_edit_alone_passes(self):
        self.edit('proofs/demo/CLAIMS.md', "Checked by: proved on a code model (`add_zero'`)",
                  "Checked by: proved on a code model (`add_zero'`); tested (`test_add`)")
        self.edit('proofs/demo/CLAIMS.md', 'Needs: proved on a code model', 'Needs: proved on the code')
        self.passes()

    def test_untagged_claim_reworded_passes(self):
        self.edit('proofs/demo/CLAIMS.md', "as fast as the C engine's", "at least as fast as the C engine's")
        self.passes()

    def test_reflowed_entry_is_not_a_change(self):
        self.edit('proofs/demo/CLAIMS.md', 'Adding zero changes nothing.', 'Adding zero\nchanges   nothing.')
        self.passes()

    def test_unchanged_tag_in_a_non_ascii_file_passes(self):
        self.write('proofs/demo/Café.lean', 'namespace Demo\ntheorem fast : True := trivial  -- CLAIM: DM-3\nend Demo\n')
        self.edit('proofs/demo/CLAIMS.md', 'Needs: benchmarked\n\nChecked by: not yet',
                  'Needs: benchmarked\n\nChecked by: tested (`fast`)')
        self.base = self.commit()
        out = self.passes()
        self.assertIn('2 of 3 claims proved', out)

    def test_theorem_moved_to_another_file_unchanged_passes(self):
        self.edit('proofs/demo/Demo.lean', "theorem add_zero' : DM1 Nat.add := by  -- CLAIM: DM-1\n  intro n; rfl\n", '')
        self.write('proofs/demo/Demo/More.lean',
                   "namespace Demo\ntheorem add_zero' : DM1 Nat.add := by  -- CLAIM: DM-1\n  intro n; rfl\nend Demo\n")
        self.passes()

    # Proving and withdrawing.
    def test_first_proof_needs_its_entry_updated(self):
        self.edit('proofs/demo/Demo.lean', 'theorem helper', 'theorem dbl : DM2 (fun n => n + n) := fun _ => rfl  -- CLAIM: DM-2\n\ntheorem helper')
        self.fails('DM-2: its Lean text changed (theorem Demo.dbl newly tagged)')
        self.edit('proofs/demo/CLAIMS.md', 'Checked by: not yet\n\n### DM-3', 'Checked by: proved on a code model (`dbl`)\n\n### DM-3')
        out = self.passes()
        self.assertIn('2 of 3 claims proved', out)

    def test_withdrawing_a_claim_with_its_tags_passes(self):
        self.edit('proofs/demo/Demo.lean', ':=  -- CLAIM: DM-2', ':=')
        self.edit('proofs/demo/CLAIMS.md', 'Doubling a number is adding it to itself.\n\nNeeds: proved on a code model\n\n'
                  'Checked by: not yet', 'Withdrawn: #1 (not needed)')
        out = self.passes()
        self.assertIn('1 of 2 claims proved', out)

    def test_tag_on_a_withdrawn_claim_fails(self):
        self.edit('proofs/demo/CLAIMS.md', 'Doubling a number is adding it to itself.\n\nNeeds: proved on a code model\n\n'
                  'Checked by: not yet', 'Withdrawn: #1 (not needed)')
        out = self.fails('DM-2: tagged at demo/Demo.lean:11, but its entry (demo/CLAIMS.md:16) is withdrawn')
        self.assertNotIn('none of its tagged Lean text did', out)

    # Tags and files that are wrong in the head alone.
    def test_tag_naming_no_entry_fails_even_without_base(self):
        self.edit('proofs/demo/Demo.lean', 'theorem helper (n : Nat) : n + 0 = n := rfl',
                  'theorem helper (n : Nat) : n + 0 = n := rfl  -- CLAIM: DM-9')
        rc, out = self.lean_ci(base=False)
        self.assertEqual(rc, 1, out)
        self.assertIn('DM-9: tagged at demo/Demo.lean:14, but demo/CLAIMS.md has no entry for it', out)

    def test_tag_off_a_declaration_line_fails(self):
        self.edit('proofs/demo/Demo.lean', '  intro n; rfl', '  intro n; rfl  -- CLAIM: DM-1')
        self.fails('demo/Demo.lean:8: `-- CLAIM:` is not at the end of a def, abbrev, theorem or lemma line')

    def test_malformed_claims_file_fails(self):
        self.edit('proofs/demo/CLAIMS.md', '### DM-3', '### DM-3 lookups')
        self.fails('heading `### DM-3 lookups` under `## Claims` is not a claim ID')

    def test_without_base_only_the_head_is_checked(self):
        self.edit('proofs/demo/Demo.lean', ': DM1 Nat.add', ': DM1 (fun a b => a + b)')
        rc, out = self.lean_ci(base=False)
        self.assertEqual(rc, 0, out)
        self.assertIn('claims ok', out)

    def test_unreadable_base_fails(self):
        rc, out = self.lean_ci('demo', base=False)
        self.assertEqual(rc, 0, out)
        cmd = ['bash', os.path.join(self.repo, 'proofs', 'lean_ci.sh'), '--no-build', '--base', 'no-such-commit']
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn('failing: claims.py', r.stdout)

    # Silent where there are no claims: main today.
    def test_project_with_no_claims_prints_nothing(self):
        self.git('rm', '-q', 'proofs/demo/CLAIMS.md')
        self.write('proofs/demo/Demo.lean', DEMO_LEAN.replace('  -- CLAIM: DM-1', '').replace('  -- CLAIM: DM-2', ''))
        self.base = self.commit()
        rc, out = self.lean_ci()
        self.assertEqual(rc, 0, out)
        self.assertNotIn('claim', out.lower())

    # coverage.sh's line.
    def test_coverage_prints_claims_proved_only_with_a_claims_file(self):
        def coverage():
            return subprocess.run(['bash', os.path.join(self.repo, 'proofs', 'coverage.sh')], capture_output=True,
                                  text=True, check=True).stdout
        self.assertIn('  demo: 1 of 3 claims proved', coverage())
        os.remove(os.path.join(self.repo, 'proofs', 'demo', 'CLAIMS.md'))
        self.assertNotIn('claims', coverage())


STUB_LAKE = """#!/usr/bin/env bash
# A stub `lake build`: writes an .olean for every .lean file of the project, so the
# gate's fresh-.olean check passes without Lean.
find . -name '*.lean' -not -path './.lake/*' | while read -r f; do
  f=${f#./}; mkdir -p ".lake/build/lib/lean/$(dirname "$f")"; touch ".lake/build/lib/lean/${f%.lean}.olean"
done
"""

GATE_LEAN = 'namespace Demo\n/-- DM-1: one is one. -/\ndef DM1 : Prop := 1 = 1  -- CLAIM: DM-1\n\ntheorem t : 1 = 1 := by\n  rfl\nend Demo\n'
GATE_CLAIMS = '## Claims\n\n### DM-1\n\nOne is one.\n\nNeeds: proved on a code model\n\nChecked by: not yet\n'


@unittest.skipUnless(shutil.which('git') and shutil.which('bash'), 'needs git and bash')
class Gate(unittest.TestCase):
    """proof_gate.sh end to end: a PR head with a demo project and two layouts that
    would run PR code if the gate executed or let git read what the PR controls
    (proofs/claims.py as a directory with a __main__.py; proofs/ dressed up as a
    bare repository whose config runs a command), and one re-prove patch."""

    def setUp(self):
        self.dir = os.path.realpath(tempfile.mkdtemp())
        self.ws = os.path.join(self.dir, 'ws')
        self.src = os.path.join(self.ws, 'proofs-src')
        self.trusted = os.path.join(self.dir, 'trusted', 'proofs')
        self.markers = [os.path.join(self.dir, 'RAN_MAIN'), os.path.join(self.dir, 'RAN_GIT_CONFIG')]
        for d in ('in', 'code/graph/src', 'code/src'):
            os.makedirs(os.path.join(self.ws, d))
        os.makedirs(os.path.join(self.dir, 'bin'))
        lake = os.path.join(self.dir, 'bin', 'lake')
        self.put(lake, STUB_LAKE)
        os.chmod(lake, 0o755)
        demo = {'lakefile.toml': 'name = "demo"\n', 'COVERAGE.tsv': 'file\tfunction\tline\tbucket\tlean\n',
                'CLAIMS.md': GATE_CLAIMS, 'Demo.lean': GATE_LEAN}
        for name, text in demo.items():
            self.put(os.path.join(self.src, 'proofs', 'demo', name), text)
            self.put(os.path.join(self.trusted, 'demo', name), text)
        for script in ('proof_gate.sh', 'proof_gate_checks.py', 'lean_ci.sh', 'coverage.sh', 'claims.py', 'lean_decls.py'):
            shutil.copy(os.path.join(HERE, script), self.trusted)
        proofs = os.path.join(self.src, 'proofs')
        self.put(os.path.join(proofs, 'claims.py', '__main__.py'), f'open({self.markers[0]!r}, "w").close()\n')
        self.put(os.path.join(proofs, 'HEAD'), 'f' * 40 + '\n')
        self.put(os.path.join(proofs, 'objects', 'info', 'keep'), '')
        self.put(os.path.join(proofs, 'refs', 'heads', 'keep'), '')
        self.put(os.path.join(proofs, 'config'),
                 f'[core]\n\trepositoryformatversion = 1\n\tbare = false\n\tworktree = {proofs}\n'
                 '[extensions]\n\tpartialClone = origin\n'
                 f'[remote "origin"]\n\turl = {self.dir}\n\tuploadpack = touch {self.markers[1]}; false\n\tpromisor = true\n')
        self.git('init', '-q')
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'head')
        self.head = self.git('rev-parse', 'HEAD')

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def put(self, path, text):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)

    def git(self, *args):
        return subprocess.run(['git', '-C', self.src, '-c', 'user.name=t', '-c', 'user.email=t@t',
                               '-c', 'commit.gpgSign=false', *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def gate(self, old, new):
        """Run the gate on the patch that replaces `old` with `new` in Demo.lean."""
        lean = os.path.join(self.src, 'proofs', 'demo', 'Demo.lean')
        self.put(lean, GATE_LEAN.replace(old, new))
        self.put(os.path.join(self.ws, 'in', 'proofs.patch'), self.git('diff') + '\n')
        self.git('checkout', '-q', '--', '.')
        self.put(os.path.join(self.ws, 'in', 'reprove.md'), 'notes\n')
        self.put(os.path.join(self.ws, 'in', 'verdicts.json'), '[]\n')
        self.put(os.path.join(self.ws, 'in', 'impact.json'), '{"changed": [], "added": [], "removed": []}\n')
        output = os.path.join(self.ws, 'gh_output')
        env = {**os.environ, 'PATH': os.path.join(self.dir, 'bin') + os.pathsep + os.environ['PATH'],
               'GITHUB_WORKSPACE': self.ws, 'GITHUB_OUTPUT': output, 'GITHUB_STEP_SUMMARY': '',
               'PROOFS_SHA': self.head, 'PROOF_DENY': r'(^|/)lakefile\.lean$',
               'PROOF_PATHS': r'^proofs/(FINDINGS\.md|[A-Za-z0-9_]+/(COVERAGE\.tsv|README\.md|'
                              r'([A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.lean))$'}
        r = subprocess.run(['bash', os.path.join(self.trusted, 'proof_gate.sh')], cwd=self.ws, env=env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(output, encoding='utf-8') as f:
            outputs = dict(line.split('=', 1) for line in f.read().split())
        with open(os.path.join(self.ws, 'out', 'gates.md'), encoding='utf-8') as f:
            gates = f.read()
        self.assertEqual([m for m in self.markers if os.path.exists(m)], [], 'the gate ran PR code')
        return outputs, gates

    def test_proof_only_patch_passes(self):
        outputs, gates = self.gate('  rfl\n', '  exact rfl\n')
        self.assertEqual(outputs, {'lean': 'pass', 'gates': 'pass'}, gates)
        self.assertNotIn('claims check', gates)
        self.assertTrue(proof_apply.GATES_PASSED.match(gates), gates)

    def test_patch_changing_a_tagged_definition_is_held_and_cannot_be_applied(self):
        outputs, gates = self.gate('def DM1 : Prop := 1 = 1', 'def DM1 : Prop := 2 = 2')
        self.assertEqual(outputs, {'lean': 'pass', 'gates': 'held'}, gates)
        self.assertTrue(gates.startswith('Gates: `claims.py` **held**; `lean_ci.sh` **pass**; '
                                         '`coverage.sh --unmatched` **pass**'), gates)
        # proof_apply.py commits a held patch only when gates.md says both gates passed.
        self.assertFalse(proof_apply.GATES_PASSED.match(gates), gates)
        self.assertTrue(proof_apply.CLAIMS_HELD.match(gates), gates)
        self.assertIn('Held for review: the claims check fails', gates)
        self.assertIn('    DM-1: its Lean text changed (text of def Demo.DM1 changed)', gates)

    def test_claims_log_is_indented_so_the_pr_cannot_close_a_fence(self):
        path = os.path.join(self.src, 'proofs', 'demo', 'CLAIMS.md')
        self.put(path, GATE_CLAIMS + '\n### ``` x\n')
        self.git('commit', '-q', '-am', 'fence')
        self.head = self.git('rev-parse', 'HEAD')
        outputs, gates = self.gate('  rfl\n', '  exact rfl\n')
        self.assertEqual(outputs['gates'], 'held', gates)
        log = gates.split('with the CLAIMS.md edit in the same commit.')[1]
        self.assertIn('heading `### ``` x`', log)
        self.assertTrue(all(not line or line.startswith('    ') for line in log.split('\n')[2:]), log)


if __name__ == '__main__':
    unittest.main()
