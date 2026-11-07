from common import *

GRAPH_ID = "profile"

class testProfile(FlowTestsBase):
    @classmethod
    def setup_class(cls):
        cls.env, cls.db = Env()
        cls.graph = cls.db.select_graph(GRAPH_ID)

    def test01_profile(self):
        q = """UNWIND range(1, 3) AS x CREATE (p:Person {v:x})"""
        profile = self.graph.profile(q)

        # A write query's plan is rooted at Commit: it builds a CommitOp and
        # runs, so the profile lists it like any other operator.
        commit_op = profile.structured_plan
        assert commit_op.name == 'Commit'

        create_op = commit_op.children[0]
        assert create_op.name == 'Create'

        unwind_op = create_op.children[0]
        assert unwind_op.name == 'Unwind'
        assert unwind_op.records_produced == 3

        #-----------------------------------------------------------------------

        q = "MATCH (p:Person) WHERE p.v > 1 RETURN p"
        profile = self.graph.profile(q)

        project_op = profile.structured_plan
        assert project_op.name == 'Project'
        assert project_op.records_produced == 2

        filter_op = project_op.children[0]
        assert filter_op.name == 'Filter'
        assert filter_op.records_produced == 2

        node_by_label_scan_op = filter_op.children[0]
        assert node_by_label_scan_op.name == 'Node By Label Scan'
        assert node_by_label_scan_op.records_produced == 3

    def test02_profile_after_op_reset(self):
        #validate that profile works properly on reset operations
        q = """MATCH (a:L)-[*]->() SET a.v = 5"""
        profile = self.graph.profile(q)

        commit_op = profile.structured_plan
        assert commit_op.name == 'Commit'

        update_op = commit_op.children[0]
        assert update_op.name == 'Update'
        assert update_op.records_produced == 0

        traverse_op = update_op.children[0]
        assert traverse_op.name == 'Conditional Variable Length Traverse'
        assert traverse_op.records_produced == 0

        scan_op = traverse_op.children[0]
        assert scan_op.name == 'Node By Label Scan'
        assert scan_op.records_produced == 0

    def test03_limit_caps_variable_length_traverse(self):
        # A LIMIT caps how many rows the operator under it packs into its first
        # batch. Operators call the emitter once before seeding their first
        # input; that empty call must not double the cap, or a var-length
        # traverse under LIMIT n walks 2n paths.
        g = self.db.select_graph("profile_limit_cap")
        try:
            g.query("""UNWIND range(1, 60) AS i
                       CREATE (:Hub {id: i})-[:R]->(:Leaf)""")
            g.query("""MATCH (h:Hub), (l:Leaf) WHERE h.id % 3 = 0
                       CREATE (h)-[:R]->(l)""")

            def find(op, name):
                if op.name == name:
                    return op
                for child in op.children:
                    found = find(child, name)
                    if found is not None:
                        return found
                return None

            for n in [1, 10, 37, 100]:
                for q in [f"MATCH (s:Hub)-[:R*1..2]->(t) RETURN t LIMIT {n}",
                          f"MATCH (s:Hub)-[:R*1..2]->(t) WITH t LIMIT {n} RETURN count(t)"]:
                    plan = g.profile(q).structured_plan
                    traverse = find(plan, 'Conditional Variable Length Traverse')
                    assert traverse.records_produced == n, q
        finally:
            g.delete()
