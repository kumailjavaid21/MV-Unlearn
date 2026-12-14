function [acc,nmi,ari] = cluster_metrics(truth, prediction)
% Arithmetic-mean NMI and adjusted Rand index, matching scikit-learn.
[~,~,truth] = unique(truth); [~,~,prediction] = unique(prediction);
n = numel(truth); c = max(truth);
counts = accumarray([prediction,truth], 1, [max(prediction),c]);
if size(counts,1) < c, counts(c,c) = 0; end
% Exact rectangular assignment with <=10 true classes in these datasets.
dp = -inf(1,2^c); dp(1) = 0; states = 0:2^c-1;
for row = 1:size(counts,1)
    previous = dp;
    for column = 1:c
        available = find(bitget(states,column) == 0);
        next = available + 2^(column-1);
        dp(next) = max(dp(next), previous(available) + counts(row,column));
    end
end
acc = dp(end)/n;
rows = sum(counts,2); cols = sum(counts,1);
[r,k,values] = find(counts);
information = sum(values/n .* log(values*n ./ (rows(r).*cols(k)')));
pr = rows(rows>0)/n; pc = cols(cols>0)/n;
entropy = -sum(pr.*log(pr)) - sum(pc.*log(pc));
if entropy < eps, nmi = 1; else, nmi = 2*information/entropy; end
choose2 = @(x) x.*(x-1)/2;
pairs = sum(choose2(counts(:))); rowPairs = sum(choose2(rows)); colPairs = sum(choose2(cols));
expected = rowPairs*colPairs/choose2(n); maximum = (rowPairs+colPairs)/2;
if abs(maximum-expected) < eps, ari = 1; else, ari = (pairs-expected)/(maximum-expected); end
end
