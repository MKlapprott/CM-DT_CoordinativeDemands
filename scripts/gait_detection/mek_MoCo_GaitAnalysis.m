%% mek_MoCo_GaitAnalysis.m
%
%
%
%
% Author: Melanie, 2026


%% Preparations


close all; clear all; clc;                                                                          % start with fresh workspace

% set paths
MAINPATH = 'Q:\Neuro\data\projects\mek_MoCo\';                                                       % adjust this path to your local environment!!!
cd(MAINPATH)

PATHIN = [MAINPATH, 'sourcedata\'];                                                       % path to raw data
PATHOUT = [MAINPATH, 'derivatives\gait\']; 

if ~isfolder(PATHOUT)                                                                             % if the path doesn't exist yet, create it
    mkdir(PATHOUT)
end


subs_info = readtable([PATHIN, 'DualTask_SampleDesc.xlsx']);
n_subs = size(subs_info, 1);

sub_names = table2cell(subs_info(:,2));
sub_names = replace(sub_names, "sub-", "sub-0");


%% Start looking for gait events

for sub = 1:n_subs

    if table2array(subs_info(sub, 3) ~= 1)

        PATHINSUB = [PATHIN, sub_names{sub}, '\motion\'];
        cd(PATHINSUB)
    
        files = dir(fullfile(PATHINSUB, '*.xdf'));                                                      % get access to data sets - xdf
        file_name = files.name;

        data = load_xdf([PATHINSUB, file_name]);                                                    % load xdf data with motion data

    end

end