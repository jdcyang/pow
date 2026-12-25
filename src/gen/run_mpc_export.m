% Generate MPC benchmark targets/*.mat using Octave.
% Replicates ClarabelBenchmarks/src/problem_sets/mpc/make_targets.m.
pkg load control
save_default_options('-mat');
repo = '/home/yang/potf/paper_bench/ClarabelBenchmarks/src/problem_sets/mpc/data_source';
cd(repo);
addpath(genpath(fullfile(repo, 'benchmarks')));
addpath(genpath(fullfile(repo, 'dataStructures')));
if ~isfolder(fullfile(repo, 'targets'))
    mkdir(fullfile(repo, 'targets'));
end
benchmarkObjects = getAllBenchmarkObjects();
count = 0;
for ii = 1:length(benchmarkObjects)
    curBenchmark = benchmarkObjects{ii};
    curVariants = curBenchmark.variants;
    for jj = 1:length(curVariants)
        label = curBenchmark.getLabel(curVariants(jj));
        fprintf('Exporting %s.mat ...\n', label);
        try
            curBenchmark.exportToMatFile(curVariants(jj));
            count = count + 1;
        catch err
            fprintf('FAILED %s: %s\n', label, err.message);
        end
    end
end
fprintf('%d benchmark variants exported\n', count);
