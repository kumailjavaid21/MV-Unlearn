% RCAGL default-demo grid on the same training rows as Python MVAG.
% Run from the project root: matlab -batch "run('matlab/run_rcagl.m')"
root = fileparts(fileparts(mfilename('fullpath')));
out = getenv('MVUNLEARN_OUTPUT');
if isempty(out), out = fullfile(root, 'results'); end
reference = fullfile(root, 'third_party', 'RCAGL');
addpath(fullfile(root, 'matlab'));
addpath(fullfile(reference, 'funs'));
if isempty(which('graphconncomp'))
    addpath(fullfile(root, 'matlab', 'compat'));
end
fprintf('MATLAB %s\n', version);
assert(~isempty(ver('stats')) && license('test','Statistics_Toolbox'), ...
    'RCAGL requires the Statistics and Machine Learning Toolbox (kmeans); nothing is installed by this wrapper.');
maxNumCompThreads(1);
% RCAGL uses parfor. A small CPU thread pool avoids a machine-wide process pool.
if ~isempty(ver('parallel')) && license('test', 'Distrib_Computing_Toolbox') && isempty(gcp('nocreate'))
    parpool('threads', 4);
end
datasets = {'Handwritten', 'BBCSport', 'Caltech101-7', 'OutdoorScene'};
configuration = jsondecode(fileread(fullfile(out, 'configuration.json')));
seeds = configuration.seeds(:)';
assert(numel(seeds) == 5, 'Five Stage A seeds required.');
gridFile = fullfile(out, 'rcagl_grid.csv');
names = {'dataset','seed','anchors','lambda','acc','nmi','ari','seconds','iterations'};
types = {'string','double','double','double','double','double','double','double','double'};
if isfile(gridFile)
    grid = readtable(gridFile, 'TextType', 'string');
else
    grid = table('Size', [0 numel(names)], 'VariableTypes', types, 'VariableNames', names);
end
baseline = table('Size', [0 numel(names)], 'VariableTypes', types, 'VariableNames', names);
labelsDir = fullfile(out, 'rcagl_labels');
if ~isfolder(labelsDir), mkdir(labelsDir); end
for d = 1:numel(datasets)
    dataset = datasets{d};
    raw = load(fullfile(root, 'data', 'raw', [dataset '.mat']));
    if isfield(raw,'y'), allY = double(raw.y(:));
    elseif isfield(raw,'Y'), allY = double(raw.Y(:));
    else, allY = double(raw.gnd(:)); end
    n = numel(allY);
    allX = raw.X(:);
    for v = 1:numel(allX)
        allX{v} = full(double(allX{v}));
        if size(allX{v},1) ~= n && size(allX{v},2) == n, allX{v} = allX{v}'; end
        assert(size(allX{v},1) == n);
    end
    for seed = seeds
        split = load(fullfile(out, 'splits', sprintf('%s_%d.mat', dataset, seed)));
        ids = double(split.train_indices(:));
        Y = allY(ids);
        X = cellfun(@(view) view(ids,:), allX, 'UniformOutput', false);
        c = numel(unique(Y));
        % Exactly the grid and order in demo_Dermatology.m.
        anchors = [c, 2*c, 3*c];
        lambdas = [1, 100, 1000, 1e6];
        bestACC = -inf; bestRow = []; bestPrediction = [];
        for m = anchors
            for lambda = lambdas
                existing = find(grid.dataset == string(dataset) & grid.seed == seed & grid.anchors == m & grid.lambda == lambda);
                predictionFile = fullfile(labelsDir, sprintf('%s_%d_m%d_l%g.mat', dataset, seed, m, lambda));
                if ~isempty(existing)
                    row = grid(existing(1),:);
                    saved = load(predictionFile); prediction = saved.prediction;
                else
                    rng(seed, 'twister'); % Reference later resets rand('twister',12).
                    clockStart = tic;
                    [~,~,~,iterations,~,prediction] = rcagl(X, Y, m, lambda);
                    seconds = toc(clockStart);
                    prediction = double(prediction(:));
                    assert(numel(prediction) == numel(Y));
                    [acc,nmi,ari] = cluster_metrics(Y, prediction);
                    row = table(string(dataset), seed, m, lambda, acc, nmi, ari, seconds, iterations, 'VariableNames', names);
                    grid = [grid; row]; %#ok<AGROW>
                    save(predictionFile, 'prediction', 'Y');
                    writetable(grid, gridFile);
                    fprintf('%s seed=%d m=%d lambda=%g ACC=%.4f NMI=%.4f ARI=%.4f time=%.3fs\n', dataset, seed, m, lambda, acc, nmi, ari, seconds);
                end
                if row.acc > bestACC
                    bestACC = row.acc; bestRow = row; bestPrediction = prediction;
                end
            end
        end
        % The published demo selects the highest ACC using ground truth.
        % Retain each trial separately, and report total grid-search runtime.
        selected = grid.dataset == string(dataset) & grid.seed == seed;
        bestRow.seconds = sum(grid.seconds(selected));
        baseline = [baseline; bestRow]; %#ok<AGROW>
        prediction = bestPrediction; %#ok<NASGU>
        save(fullfile(labelsDir, sprintf('%s_%d_best.mat', dataset, seed)), 'prediction', 'Y');
        writetable(baseline, fullfile(out, 'rcagl_baseline.csv'));
    end
end

