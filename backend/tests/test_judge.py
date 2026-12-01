"""Deterministic tools, NL extraction, router, budget kill-switch, and judge rubric tests (CO4–CO6)."""

from __future__ import annotations

import os
import unittest

os.environ["APP_ENV"] = "test"
os.environ["ROUTER_MODE"] = "heuristic"

from app.llm.router import IntentLabel, QueryRouter
from app.tools.academic_tools import execute_allow_listed_tool, extract_tool_args_from_query


def score_response_rubric(
    answer: str, citations_count: int, abstained: bool, expected_abstain: bool
) -> dict[str, int]:
    """Deterministic calibration rubric mirroring the LLM-as-a-judge criteria."""
    abstention_match = 1 if abstained == expected_abstain else 0
    citation_score = 1 if (abstained or citations_count >= 1) else 0
    completeness = 1 if len(answer.strip()) >= 15 else 0
    return {
        "abstention_match": abstention_match,
        "citation_score": citation_score,
        "completeness": completeness,
        "total": abstention_match + citation_score + completeness,
    }


class TestJudgeToolsAndRouter(unittest.TestCase):
    def test_calculate_cgpa_target_modes(self) -> None:
        # Target SGPA mode
        target_res = execute_allow_listed_tool(
            "calculate_cgpa_target",
            {
                "current_cgpa": 7.5,
                "completed_credits": 80,
                "target_cgpa": 8.0,
                "remaining_credits": 40,
            },
        )
        self.assertEqual(target_res["mode"], "target_sgpa")
        self.assertEqual(target_res["required_sgpa"], 9.0)
        self.assertTrue(target_res["achievable"])

        # Weighted CGPA from courses mode
        course_res = execute_allow_listed_tool(
            "calculate_cgpa_target",
            {
                "courses": [
                    {"course_code": "25CS2207E", "credits": 4, "grade_point": 9.0},
                    {"course_code": "25CS2104R", "credits": 3, "grade_point": 8.0},
                ]
            },
        )
        self.assertEqual(course_res["total_credits"], 7.0)
        self.assertEqual(course_res["cgpa"], 8.57)

    def test_check_attendance_eligibility_zones(self) -> None:
        eligible = execute_allow_listed_tool(
            "check_attendance_eligibility",
            {"attended_classes": 40, "total_classes": 45, "required_percentage": 75.0},
        )
        self.assertEqual(eligible["status"], "eligible")
        self.assertGreater(eligible["classes_can_miss"], 0)

        condonation = execute_allow_listed_tool(
            "check_attendance_eligibility",
            {"attended_classes": 35, "total_classes": 50, "required_percentage": 75.0},
        )
        self.assertEqual(condonation["status"], "condonation_zone")

        detained = execute_allow_listed_tool(
            "check_attendance_eligibility",
            {"attended_classes": 30, "total_classes": 50, "required_percentage": 75.0},
        )
        self.assertEqual(detained["status"], "detained")
        self.assertEqual(detained["classes_needed_to_recover"], 30)

    def test_get_exam_schedule(self) -> None:
        found = execute_allow_listed_tool("get_exam_schedule", {"course_code": "25CS2207E"})
        self.assertTrue(found["found"])
        self.assertEqual(found["exam_date"], "2026-05-12")

        missing = execute_allow_listed_tool("get_exam_schedule", {"course_code": "99XX9999"})
        self.assertFalse(missing["found"])

    def test_disallowed_tool_rejected(self) -> None:
        with self.assertRaises(ValueError):
            execute_allow_listed_tool("delete_database", {})

    def test_nl_tool_arg_extraction_and_routing(self) -> None:
        router = QueryRouter()
        d1 = router.route("I attended 38 out of 50 classes, am I eligible?")
        self.assertEqual(d1.intent, IntentLabel.TOOL_CALL)
        self.assertEqual(d1.suggested_tool, "check_attendance_eligibility")
        self.assertEqual(d1.extracted_tool_args, {"attended_classes": 38, "total_classes": 50})

        d2 = router.route("What is the exam schedule for 25CS2207E?")
        self.assertEqual(d2.intent, IntentLabel.TOOL_CALL)
        self.assertEqual(d2.extracted_tool_args, {"course_code": "25CS2207E"})

        cgpa_args = extract_tool_args_from_query(
            "calculate_cgpa_target",
            "My current CGPA is 7.5 over 80 credits; target 8.0 with 40 remaining credits.",
        )
        self.assertEqual(
            cgpa_args,
            {
                "current_cgpa": 7.5,
                "completed_credits": 80.0,
                "target_cgpa": 8.0,
                "remaining_credits": 40.0,
            },
        )

        d_abstain = router.route("హాస్టల్ గదిలో పెంపుడు కుక్కను ఉంచుకోవచ్చా?")
        self.assertEqual(d_abstain.intent, IntentLabel.ABSTAIN)
        self.assertEqual(d_abstain.language, "te")

        # Explicit language requests written in English letters must resolve to the target language
        self.assertEqual(router.route("what every file in GEN AI explain it in telugu").language, "te")
        self.assertEqual(router.route("explain CNNP handout in hindi").language, "hi")
        self.assertEqual(router.route("summarize AOOP in tamil").language, "ta")
        self.assertEqual(router.route("explain Week 1 in tenglish").language, "code_mixed")

    def test_judge_rubric_calibration(self) -> None:
        good = score_response_rubric(
            "Minimum attendance required is 75%.", citations_count=1, abstained=False, expected_abstain=False
        )
        self.assertEqual(good["total"], 3)

        hallucinated = score_response_rubric(
            "Pets are allowed.", citations_count=0, abstained=False, expected_abstain=True
        )
        self.assertLess(hallucinated["total"], 2)


if __name__ == "__main__":
    unittest.main()
