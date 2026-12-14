% Published RCAGL on exactly the frozen v2 input matrices and splits.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'results','v2');
addpath(fullfile(root,'matlab'));
addpath(fullfile(root,'third_party','RCAGL','funs'));
if isempty(which('graphconncomp')), addpath(fullfile(root,'matlab','compat')); end
assert(~isempty(ver('stats')) && license('test','Statistics_Toolbox'), 'Statistics and Machine Learning Toolbox is required.');
maxNumCompThreads(1);
config=jsondecode(fileread(fullfile(out,'configuration.json')));
datasets={'Handwritten','BBCSport','Caltech101-7','OutdoorScene'};
names={'dataset','seed','anchors','lambda','acc','nmi','ari','seconds','iterations','final_objective','converged','effective_clusters','n_train'};
types={'string','double','double','double','double','double','double','double','double','double','logical','double','double'};
grid=table('Size',[0,numel(names)],'VariableTypes',types,'VariableNames',names);
baseline=grid;
for d=1:numel(datasets)
    dataset=datasets{d};
    for seed=config.seeds(:)'
        input=load(fullfile(out,'jobs',sprintf('%s_%d',dataset,seed),'preprocessed.mat'));
        X=input.X; Y=input.Y(:); c=numel(unique(Y)); n=numel(Y);
        bestACC=-inf; best=[]; total=0;
        for anchors=[c,2*c,3*c]
            for lambda=[1,100,1000,1e6]
                rng(seed,'twister'); started=tic;
                [~,~,~,iterations,obj,prediction]=rcagl(X,Y,anchors,lambda);
                seconds=toc(started); total=total+seconds;
                [acc,nmi,ari]=cluster_metrics(Y,double(prediction(:)));
                converged=(obj(end)<1e-10) || (numel(obj)>1 && abs(obj(end)-obj(end-1))/max(abs(obj(end-1)),eps)<1e-4);
                [~,~,groups]=unique(prediction); counts=accumarray(groups(:),1);
                effective=sum(counts>=.01*n);
                row=table(string(dataset),seed,anchors,lambda,acc,nmi,ari,seconds,iterations,obj(end),converged,effective,n,'VariableNames',names);
                grid=[grid;row]; %#ok<AGROW>
                writetable(grid,fullfile(out,'rcagl_grid.csv'));
                if acc>bestACC, bestACC=acc; best=row; end
                fprintf('%s seed=%d anchors=%d lambda=%g ACC=%.4f time=%.3fs\n',dataset,seed,anchors,lambda,acc,seconds);
            end
        end
        best.seconds=total;
        baseline=[baseline;best]; %#ok<AGROW>
        writetable(baseline,fullfile(out,'rcagl_baseline.csv'));
    end
end
