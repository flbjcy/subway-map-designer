"""Run when the separately prepared local dataset is present."""
from pathlib import Path
import json
import pytest
from subway_designer.data import load_split,ensure_allowed

DATA=Path(__file__).resolve().parents[1]/'data/amap'

@pytest.mark.skipif(not (DATA/'split.json').exists(),reason='Local source dataset not included in code release')
def test_split_grouping_and_source_station_separation():
    d=json.loads((DATA/'split.json').read_text())
    assert set(d['train']).isdisjoint(d['validation'])
    assert {d['grouping'][n] for n in d['train']}.isdisjoint({d['grouping'][n] for n in d['validation']})
    for name in d['train']+d['validation']:ensure_allowed(name)
    train=load_split(DATA,'train');val=load_split(DATA,'validation')
    assert {i for g in train for i in g.ids}.isdisjoint({i for g in val for i in g.ids})
    assert len(train)==38 and len(val)==7
