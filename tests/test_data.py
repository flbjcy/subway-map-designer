import pytest
from subway_designer.data import ensure_allowed,Graph
from subway_designer.synthetic import examples

@pytest.mark.parametrize('city',['Beijing','Boston','Wuxi','Macau','Macao',"Xi'an",'Xi’an','aomen'])
def test_test_city_exclusions(city):
    with pytest.raises(ValueError):ensure_allowed(city)

@pytest.mark.parametrize('city',['xianggang','xiangtan','xiangxi','shanghai','london'])
def test_similar_names_are_not_false_exclusions(city):
    ensure_allowed(city)

def test_topology_validation_catches_dropped_connection():
    d=examples()[1].as_dict();d['edges']=d['edges'][:-1]
    with pytest.raises(AssertionError):Graph.from_dict(d)
