% Base-MATLAB verification, independent of the unavailable stats toolbox.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'matlab')); addpath(fullfile(root,'matlab','compat'));
fixture = load(fullfile(root,'results','matlab_helpers_fixture.mat'));
for i = 1:numel(fixture.truth)
    [a,n,r] = cluster_metrics(fixture.truth{i}(:), fixture.prediction{i}(:));
    assert(max(abs([a,n,r] - fixture.expected(i,:))) < 1e-12);
end
adjacency = sparse([1 2 3 4],[2 1 4 3],1,5,5);
[count,labels] = graphconncomp(adjacency);
assert(count == 3 && labels(1) == labels(2) && labels(3) == labels(4));
assert(labels(1) ~= labels(3) && labels(5) ~= labels(1) && labels(5) ~= labels(3));
fprintf('MATLAB metric and graph compatibility checks passed.\n');
