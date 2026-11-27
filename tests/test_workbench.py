import pytest
from platebath.entry import app
from platebath.pipeline import execute, open_fixture, preview

ROUTE = '/api/platebath'


def test_preset_workbench_has_real_business_rows():
    output = app.test_client().get(ROUTE+'/overview').get_json()
    assert len(output['metrics']) == 5 and len(output['sections']) == 9
    assert len(output['rows']) >= 10
    assert output['model'] == 'CART 槽位厚差回归'
    assert output['sections'][8]['key'] == 'holdover_handoff'
    assert {'留架', '暂停', '待核'} & {row['去向'] for row in output['handoff']['rows']}


def test_scenario_reallocates_business_capacity():
    test_client = app.test_client()
    tight = test_client.post(ROUTE+'/run',json={'capacity':1}).get_json()
    wide = test_client.post(ROUTE+'/run',json={'capacity':60,'strategy':'focus'}).get_json()
    assert tight['feature_stamp'] == wide['feature_stamp']
    assert tight['rows'] != wide['rows']
    assert tight['run_id'] != wide['run_id']


def test_windows_refuse_bad_document():
    response = app.test_client().post(ROUTE+'/run',json={'records':[{}]})
    assert response.status_code == 422 and response.get_json()['code'] == 'INVALID_BATCH'


def test_exact_health_and_template_match():
    test_client = app.test_client()
    assert test_client.get('/health').get_json() == {'status':'ok','service':'platebath'}
    assert '镀层复测工作台' in test_client.get('/').get_data(as_text=True)
    assert test_client.get('/static/desk.js').status_code == 200


def test_entered_data_matches_preset_when_identical():
    result = app.test_client().post(ROUTE+'/run',json=open_fixture())
    assert result.status_code == 200
    assert result.get_json()['run_id'] == preview()['run_id']


def test_input_order_cannot_change_disposition():
    dataset = open_fixture()
    forward = execute(dataset['records'])
    backward = execute(list(reversed(dataset['records'])))
    assert forward['run_id'] == backward['run_id']
    assert forward['rows'] == backward['rows']


def test_changed_profile_fetches_matching_stage():
    web = app.test_client()
    run = web.post(ROUTE+'/run',json={'capacity':6, 'strategy':'focus'}).get_json()
    found = web.get(ROUTE+'/stages/'+run['sections'][6]['key']+'?capacity=6&strategy=focus')
    assert found.status_code == 200
    assert found.get_json() == {**run['sections'][6],'run_id':run['run_id']}


@pytest.mark.parametrize('capacity',[0,True,61,None,'8',3.5])
def test_capacity_type_check(capacity):
    response = app.test_client().post(ROUTE+'/run',json={'capacity':capacity})
    assert response.status_code == 422


@pytest.mark.parametrize('rack_capacity',[0,241,True,'12',12.5])
def test_rack_capacity_type_check(rack_capacity):
    response = app.test_client().post(ROUTE+'/run',json={'rack_capacity':rack_capacity})
    assert response.status_code == 422


def test_handoff_stage_and_rack_capacity_take_effect():
    client = app.test_client()
    tight = client.post(ROUTE+'/run',json={'rack_capacity':8}).get_json()
    loose = client.post(ROUTE+'/run',json={'rack_capacity':30}).get_json()
    assert tight['handoff']['rack_capacity'] == 8
    assert loose['handoff']['rack_capacity'] == 30
    assert tight['handoff']['held'] <= loose['handoff']['held']
    stage = client.get(ROUTE+'/stages/holdover_handoff').get_json()
    assert stage['key'] == 'holdover_handoff'
    assert any(row.get('去向') for row in stage['records'])
