from mvunlearn.v7.common import elapsed_accounting


def test_interruption_is_separate_from_calendar_and_active_lower_bound():
    m=dict(budget_started_epoch=100,interruptions=[dict(last_checkpoint_epoch=150,resumed_epoch=350)])
    result=elapsed_accounting(m,now=400)
    assert result==dict(calendar_span_seconds=300,unobserved_window_seconds=200,accounted_execution_seconds_lower_bound=100)
    assert elapsed_accounting(m,now=200)['accounted_execution_seconds_lower_bound']==50


def test_uninterrupted_clock_remains_calendar_wall_time():
    assert elapsed_accounting(dict(budget_started_epoch=100),now=160)['accounted_execution_seconds_lower_bound']==60
