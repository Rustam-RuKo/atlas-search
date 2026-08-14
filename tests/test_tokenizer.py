import unittest

from atlas_search.tokenizer import MultilingualTokenizer, Tokenizer


class TokenizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = Tokenizer()

    def test_normalizes_case_and_punctuation(self) -> None:
        self.assertEqual(
            self.tokenizer.tokenize("Computer Science, AI!"),
            ["computer", "science", "ai"],
        )

    def test_supports_unicode_and_numbers(self) -> None:
        self.assertEqual(
            self.tokenizer.tokenize("РУССКИЙ HSK-3 中文"),
            ["русский", "hsk", "3", "中文"],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(self.tokenizer.tokenize("   "), [])

    def test_unique_terms_preserve_order(self) -> None:
        self.assertEqual(
            self.tokenizer.unique_terms("python search python engine"),
            ("python", "search", "engine"),
        )


class MultilingualTokenizerTests(unittest.TestCase):
    def test_english_stems_inflections_and_removes_stop_words(self) -> None:
        tokenizer = MultilingualTokenizer()
        self.assertEqual(tokenizer.tokenize("the algorithms searched"), ["algorithm", "search"])

    def test_russian_analyzer_normalizes_inflections(self) -> None:
        tokenizer = MultilingualTokenizer()
        self.assertEqual(tokenizer.tokenize("компьютерные системы"), ["компьютерн", "систем"])

    def test_uzbek_analyzer_normalizes_apostrophe_and_suffix(self) -> None:
        tokenizer = MultilingualTokenizer(default_language="uzbek")
        self.assertEqual(tokenizer.tokenize("O‘quvchilardan"), ["o'quvchi"])

    def test_explicit_uzbek_analyzer_handles_plain_latin_text(self) -> None:
        tokenizer = MultilingualTokenizer()
        self.assertEqual(tokenizer.tokenize_for_language("talabalar uchun", "Uzbek"), ["talaba"])


if __name__ == "__main__":
    unittest.main()
