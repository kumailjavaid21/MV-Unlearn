def test_corrected_kernels_match_unmodified_toy_given_recorded_random_choices():
    from mvunlearn.v7.ginart_validation import forward_validation
    result=forward_validation()
    assert len(result)==2 and result.passed.all()
