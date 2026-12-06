import unittest
from cartridge_oracle import visible_answer


class ProtocolTests(unittest.TestCase):
    def test_complete_reasoned_and_direct_answers(self):
        thought = '<|message_model|><|content_thinking|>coral<|end_message|>'
        final = '<|message_model|><|content_text|>amber<|end_message|><|content_model_end_sampling|>'
        for prefix in ('', thought, thought * 2):
            self.assertEqual(visible_answer(prefix + final), 'amber')

    def test_no_answer_leaks_from_hidden_tool_or_truncation(self):
        for sample in ['amber','<|message_model|><|content_thinking|>amber',
                       '<|message_tool|><|content_text|>amber<|end_message|>',
                       '<|message_model|><|content_text|>amber<|end_message|>']:
            self.assertIsNone(visible_answer(sample))
