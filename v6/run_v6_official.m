function run_v6_official(inputFile, outputDir, kind)
root=fileparts(fileparts(mfilename('fullpath')));
maxNumCompThreads(1);
fprintf('MATLAB %s; maxNumCompThreads=1\n',version);
data=load(inputFile);X=data.X(:)';y=double(data.y(:));c=double(data.c);seed=double(data.seed);
addpath(fullfile(root,'matlab'));
if ~isempty(ver('parallel')) && license('test','Distrib_Computing_Toolbox')
    if isempty(gcp('nocreate')),parpool('Processes',4);end
    pctRunOnAll maxNumCompThreads(1);
end
if strcmp(kind,'lmvsc')
    addpath(fullfile(root,'third_party','LMVSC'));
    assert(~isempty(which('quadprog')),'Official LMVSC requires installed Optimization Toolbox (quadprog).');
    % runlmv lists [c,50,100], rather than one default. Use its first value c
    % for the specified default-anchor comparison; alpha alone is label-tuned.
    m=c;H=cell(1,numel(X));
    anchorsFile=fullfile(outputDir,'anchors.mat');
    if isfile(anchorsFile)
        a=load(anchorsFile);H=a.H;
    else
        parfor v=1:numel(X)
            rand('twister',5489);
            [~,H{v}]=litekmeans(X{v},m,'MaxIter',100,'Replicates',10);
        end
        save(anchorsFile,'H','m');
    end
    alphas=[.001,.01,.1,1,10,100,1000];
    for alpha=alphas
        destination=fullfile(outputDir,sprintf('alpha_%g.mat',alpha));
        if isfile(destination),continue;end
        started=tic;[U,labels]=lmv(X,y,H,alpha);seconds=toc(started);
        save(destination,'H','labels','U','alpha','seconds','y','-v7');
        fprintf('LMVSC seed=%d alpha=%g time=%g\n',seed,alpha,seconds);
    end
else
    addpath(fullfile(root,'third_party','RCAGL','funs'));
    if isempty(which('graphconncomp')),addpath(fullfile(root,'matlab','compat'));end
    for m=[c,2*c,3*c]
        for lambda=[1,100,1000,1e6]
            destination=fullfile(outputDir,sprintf('trial_m%d_l%g.mat',m,lambda));
            if isfile(destination),continue;end
            rng(seed,'twister');started=tic;
            [~,~,~,iterations,~,labels]=rcagl(X,y,m,lambda);seconds=toc(started);
            save(destination,'labels','m','lambda','seconds','iterations','y','-v7');
        end
    end
end
end
