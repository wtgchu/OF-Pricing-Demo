from pathlib import Path

def test_summary_is_single_source_of_truth():
    src=Path(__file__).with_name('app.py').read_text()
    assert "card('Current OF',of" in src
    assert "card('MC / CNTR',q['mc3_per_cntr']" in src
    assert 'Suggested OF' in src
    assert "recommended_of=float(best['OF'])" in src
    assert src.count('render_pricing_summary()') == 3
    assert "card('Lowest OF',1." not in src
    assert "card('MC0 / CNTR',q['mc0_per_cntr']" not in src
