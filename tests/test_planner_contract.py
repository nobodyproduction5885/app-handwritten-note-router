from __future__ import annotations

from copy import deepcopy
import unittest

from note_router.operational.planner import PlannerContractError, validate_planner_data


def valid():
    stamp="2026-01-01T00:00:00Z"
    return {"version":2,"projects":[{"id":"p","name":"P","description":"D","priority":1,"pinned":False,"createdAt":stamp,"updatedAt":stamp}],
      "buckets":[{"id":"b","projectId":"p","name":"B","description":"D","templateDefinitionId":None,"priority":1,"pinned":False,"createdAt":stamp,"updatedAt":stamp}],
      "tasks":[{"id":"t","projectId":"p","bucketId":"b","title":"T","description":"D","priority":1,"resourceTags":["a","b"],"pinned":False,"completed":False,"archivedAt":None,"createdAt":stamp,"updatedAt":stamp}],"templates":[],"templateDefinitions":[]}


class PlannerContractTests(unittest.TestCase):
    def reject(self, mutate):
        value=valid(); mutate(value)
        with self.assertRaises(PlannerContractError): validate_planner_data(value)

    def test_strict_contract_rejections(self):
        self.reject(lambda v:v["projects"][0].pop("description"))
        self.reject(lambda v:v["buckets"][0].pop("description"))
        self.reject(lambda v:v["tasks"][0].update(priority="medium"))
        self.reject(lambda v:v["buckets"][0].update(projectId="missing"))
        self.reject(lambda v:v["tasks"][0].update(projectId="missing"))
        self.reject(lambda v:v.update(projects=v["projects"]+[{**v["projects"][0],"id":"p2"}], tasks=[{**v["tasks"][0],"projectId":"p2"}]))
        for tags in (["b","a"],["A"],[""],["a","a"]):
            self.reject(lambda v,tags=tags:v["tasks"][0].update(resourceTags=tags))
        self.reject(lambda v:v["tasks"][0].update(id="b"))
