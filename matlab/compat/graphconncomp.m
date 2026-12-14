function [ncomp, labels] = graphconncomp(adjacency, varargin)
% Compatibility for RCAGL's symmetric bipartite graph on MATLAB R2024b.
% This wrapper is our code; the reference is untouched. Directed variants
% are intentionally unsupported because RCAGL only passes symmetric graphs.
assert(isempty(varargin), 'Only RCAGL''s one-argument call is supported.');
assert(isequal(spones(adjacency), spones(adjacency')), 'Expected symmetric graph.');
labels = conncomp(graph(spones(adjacency), 'upper'));
ncomp = max(labels);
end
