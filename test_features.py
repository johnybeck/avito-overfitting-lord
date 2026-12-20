"""Проверки на искусственных репликах. Архив переписок и видеокарта не нужны."""
import contextlib
import csv
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import run_features as sol


def chat(text, seller=False):
    return {"side": seller, "text": text}


def example(messages, vertical="Goods", target="NONE", cid="00042"):
    return {"messages": messages, "chat_id": cid, "vertical": vertical, "target": target}


def prices(s):
    return [(m[0], float(value)) for m, value in sol.message_options(s)]


class PriceTests(unittest.TestCase):
    def test_cooling_is_optional(self):
        with patch.object(sol, "COOL_AT", None), patch.object(sol, "temperature_c") as read:
            sol.cool_if_needed()
            read.assert_not_called()

    def test_cooling_waits_until_lower_temperature(self):
        with (patch.object(sol, "COOL_AT", 79), patch.object(sol, "NEXT_TEMP_CHECK", 0.),
              patch.object(sol, "temperature_c", side_effect=[80, 75, 72]) as read,
              patch("time.sleep") as wait, contextlib.redirect_stdout(StringIO())):
            sol.cool_if_needed()
            self.assertEqual(wait.call_count, 2)
            self.assertEqual(read.call_count, 3)

    def test_exact_f1(self):
        actual = ["12 000", "100", "NONE"]
        predicted = ["12000", "100", "9"]
        self.assertAlmostEqual(sol.exact_f1(actual, predicted), .4)
        self.assertEqual(sol.exact_f1(["NONE"], ["NONE"]), 0)

    def test_category_average(self):
        frame = pd.DataFrame({"vertical": ["Transport"]*5 + ["Goods","Realty","Services"],
                              "target": ["20"]*8})
        result = sol.evaluate(frame, ["20"]*5 + ["NONE"]*3)
        self.assertEqual(result["Macro-F1"], .25)

    def test_equal_models_have_zero_paired_delta(self):
        frame = pd.DataFrame({"vertical": sol.verticals * 2, "target": ["20"]*4 + ["NONE"]*4})
        prediction = np.array(["20", "NONE", "10", "20"]*2)
        delta = sol.paired_delta(frame, prediction, prediction, iterations=100)
        np.testing.assert_array_equal(delta.values, np.zeros((5, 3)))

    def test_paired_delta_direction(self):
        frame = pd.DataFrame({"vertical": sol.verticals, "target": ["20"]*4})
        delta = sol.paired_delta(frame, ["NONE"]*4, ["20"]*4, iterations=50)
        np.testing.assert_array_equal(delta.values, np.ones((5, 3)))

    def test_base_combines_tiny_features_and_direct_base_scores(self):
        # Подменяем только тяжёлые расчёты и проверяем выбор прогнозов и порогов.
        rows = [example([chat("Готов за 10к.")], v, "10к", str(i))
                for i, v in enumerate(sol.verticals)]
        val = pd.DataFrame(rows)
        test = val.drop(columns="target")
        train = pd.DataFrame(rows * 4)
        tiny = np.array([.80, .00, .00, .45])
        base = np.array([.10, .80, .65, .10])
        def direct(p):
            return {"val": p, "test": p}

        def joint(linear, model, frame, table, probabilities):
            np.testing.assert_array_equal(probabilities, tiny)
            return np.full(len(table), .40)

        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(StringIO()))
            stack.enter_context(patch.dict("sys.modules", {"torch": Mock()}))
            for name, result in {
                "text_matrix": None, "text_oof": np.zeros(len(train)), "all_features": None,
                "prepare_gpu": (None, None), "encode_candidates": None,
                "rubert_oof": [np.zeros(len(train))], "fit_joint": None, "learn_text": None,
                "full_gpu_predictions": direct(tiny), "base_tokenizer": (None, None),
                "base_for_splits": direct(base),
            }.items():
                stack.enter_context(patch.object(sol, name, return_value=result))
            stack.enter_context(patch.object(sol, "predict_joint", side_effect=joint))
            for mode, expected in [("gpu", ["10к", "NONE", "NONE", "10к"]),
                                   ("base", ["NONE", "10к", "10к", "10к"])]:
                answers = sol.solve(train, val, test, mode)
                for split in ("val", "test"):
                    self.assertEqual(answers[split].tolist(), expected)

    def test_buyers_only(self):
        messages = [chat("Готов отдать за 10000.", True), chat("Спасибо.")]
        self.assertEqual(sol.find_extended(messages), [])

    def test_exact_text_and_multiplier(self):
        self.assertEqual(prices("Заберу за 12,5К!"), [("12,5К", 12500)])
        self.assertEqual(prices("Бюджет 25 т.р."), [("25 т.р.", 25000)])
        self.assertEqual(prices("Дам 12\u202f000 ₽"), [("12\u202f000 ₽", 12000)])
        self.assertEqual(prices("За 2,5 млн рублей?"), [("2,5 млн рублей", 2_500_000)])

    def test_words_and_compounds(self):
        self.assertEqual(prices("Могу миллион двести."), [("миллион двести", 1_200_000)])
        self.assertEqual(prices("Предлагаю пятьсот тысяч рублей"), [("пятьсот тысяч рублей", 500_000)])
        self.assertEqual(prices("Есть 1 млн 200"), [("1 млн 200", 1_200_000)])
        self.assertEqual(prices("У меня один вопрос."), [])

    def test_markup(self):
        self.assertEqual(prices(r"<PERSON_NAME-12> <PHONE-555> \ud83d\ude00 За 6000?"), [("6000", 6000)])

    def test_no_candidates_and_threshold(self):
        frame = pd.DataFrame([example([chat("Спасибо")]), example([chat("Готов за 10к.")])])
        table = sol.candidate_table(frame, sol.find_extended)
        self.assertEqual(sol.apply_thresholds(frame, table, [.4], {"Goods": .4}).tolist(), ["NONE", "10к"])
        self.assertEqual(sol.apply_thresholds(frame, table, [.39], {"Goods": .4}).tolist(), ["NONE", "NONE"])

    def test_filter_and_fallback(self):
        messages = [chat("Скидку 500 рублей?"), chat("За 8000 с доставкой заберу.")]
        frame = pd.DataFrame([example(messages)])
        table = sol.candidate_table(frame, sol.find_extended)
        prob = sol.enforce_rules(table, [.97, .68])
        np.testing.assert_allclose(prob, [0, .68])
        self.assertEqual(sol.apply_thresholds(frame, table, prob, {"Goods": .5})[0], "8000")

    def test_exclude_fee_or_competitor(self):
        for phrase in ["Доставка 500 рублей?", "Возможна скидка 10%?", "Нашёл за 7 тысяч в другом магазине."]:
            row = pd.DataFrame([example([chat(phrase)])])
            table = sol.candidate_table(row, sol.find_extended)
            self.assertEqual(len(table), 1)
            self.assertEqual(sol.enforce_rules(table, [.9])[0], 0.)

    def test_repeated_prices(self):
        frame = pd.DataFrame([example([chat("Даю 10к"), chat("За 10к? Или за 11к?")], target="10к")])
        table = sol.candidate_table(frame, sol.find_extended)
        self.assertEqual(sol.candidate_labels(frame, table).tolist(), [1,1,0])
        f = sol.competitor_features(table, np.array([3., 1., 2.]))
        self.assertEqual([x["top_other"] for x in f], [2.,2.,3.])

    def test_group_integrity(self):
        frame = pd.DataFrame([example([chat("Даю 10к, максимум 11к")], cid=str(i),
                                      target="11к" if i%2 else "NONE") for i in range(24)])
        table = sol.candidate_table(frame, sol.find_extended)
        ids = sol.candidate_folds(frame, table)
        self.assertEqual(set(ids), {0,1,2,3})
        self.assertTrue((table.assign(fold=ids).groupby("row")["fold"].nunique()==1).all())

    def test_seller_vs_buyer_context(self):
        msgs = [chat("Ниже 15000 не соглашусь.", True), chat("К 18 приеду, за 12 тысяч куплю.")]
        frame = pd.DataFrame([example(msgs)])
        t = sol.candidate_table(frame, sol.find_extended)
        texts = [sol.marked_context(r, msgs) for r in t.itertuples(index=False)]
        self.assertEqual(len(texts), 2)
        self.assertIn("[MASK] 18 [MASK]", texts[0])
        self.assertIn("[MASK] 12 тысяч [MASK]", texts[1])
        self.assertTrue(all(x.count("[MASK]")==2 for x in texts))
        self.assertTrue(all("ранее продавец" in x for x in texts))

    def test_mix_is_on_candidates_not_final_answers(self):
        gbdt = np.array([.5,.4,.7])
        bert = np.array([.25,.1,.95])
        np.testing.assert_allclose(sol.mix_final(gbdt, bert), [.4375,.325,.7625])

    def test_no_self_in_text_oof(self):
        from scipy.sparse import csr_matrix
        x = csr_matrix(np.eye(24, dtype=np.float32))
        ids = np.repeat(np.arange(4), 6)
        y = np.arange(24) % 2
        original = sol.text_oof(x, y, ids)
        altered = y.copy()
        altered[ids==2] = 1 - altered[ids==2]
        # Изменив разметку проверочной части, не должны изменить её собственные оценки.
        changed = sol.text_oof(x, altered, ids)
        np.testing.assert_array_equal(original[ids==2], changed[ids==2])

    def test_currency_comma_remains_in_answer(self):
        frame = pd.DataFrame([example([chat("В 16 подъеду, за 7,5 тыс руб заберу.")])])
        table = sol.candidate_table(frame, sol.find_extended)
        chosen = sol.apply_thresholds(frame, table, [.01,.8], sol.CPU_CUTS)
        self.assertEqual(chosen[0], "7,5 тыс руб")

    def test_csv_and_seller_protection(self):
        frame = pd.DataFrame([example([chat("Предлагаю 3,5к.")], cid="0009"),
                              example([chat("Минимум 5000", True)], cid="0010")])
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(StringIO()):
            path = Path(d) / "prediction.csv"
            sol.export_answer(frame, ["3,5к","NONE"], path)
            with path.open(encoding="utf-8", newline="") as src:
                self.assertEqual(list(csv.reader(src)), [["chat_id","target_price"],["0009","3,5к"],["0010","NONE"]])
            with self.assertRaises(AssertionError):
                sol.export_answer(frame, ["3,5к","5000"],path)


if __name__ == "__main__":
    unittest.main()
