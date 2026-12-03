% EasySpin references for pepper with Opt.Method = 'perturb1'/'perturb2' and
% strain broadening (HStrain, gStrain, AStrain) on S = 1/2 systems with several
% nuclei.  resfields_perturb.m computes the strain widths itself; torchspin up
% to 0.9.41 solved these cases with the matrix solver instead.
%
% Frames with gStrain/AStrain are untilted: EasySpin squares the strain matrix
% element-wise, torchspin takes the matrix square, and the two agree only for a
% diagonal strain matrix (KNOWN_LIMITATIONS, B84).
%
% Run with EasySpin on the path:
%   matlab -batch "addpath('<...>/EasySpin/easyspin'); run('<...>/tests/data/generate_pepper_perturb_strain_refs.m')"
%
% Saved to ref_pepper_perturb_strain.mat (-v7) as a cell array `cases`; each
% case stores name, Sys, Exp, Opt and the spectrum (B, spc).
clear all
fprintf('Generating strained perturbation references...\n');
cases = {};

% Four spin-1/2 nuclei with tilted hyperfine frames, rhombic g, HStrain
SysH = struct('S',1/2,'g',[1.96 2.01 2.05],'Nucs','31P,31P,57Fe,57Fe', ...
  'A',[5 3.5 2.5; 0.4 0.5 0.6; 15 24 20; 50 45 32], ...
  'AFrame',[-0.2 0.9 -0.3; -0.35 -0.45 0; -0.4 0.4 0.6; 1.3 -0.5 -1.1], ...
  'HStrain',[40 20 25],'lw',[1 0.2]);
ExpH = struct('mwFreq',9.64,'Range',[325 362],'nPoints',1480,'Harmonic',1);
for m = {'perturb1','perturb2'}
  cases{end+1} = mk(['hstrain_4nuc_' m{1}], SysH, ExpH, struct('GridSize',[19 4],'Method',m{1})); %#ok<AGROW>
end
ExpH0 = ExpH; ExpH0.Harmonic = 0;
cases{end+1} = mk('hstrain_4nuc_absorption', SysH, ExpH0, struct('GridSize',[19 4],'Method','perturb'));

% HStrain and gStrain together, three nuclei, no convolution line width
SysHG = struct('S',1/2,'g',[2.00 2.06 2.20],'Nucs','1H,13C,31P', ...
  'A',[12 14 20; 30 32 45; 60 70 95],'AFrame',[0 0 0; 0.3 0.5 0; -0.6 0.2 1.0], ...
  'HStrain',[15 25 40],'gStrain',[0.004 0.006 0.015]);
ExpHG = struct('mwFreq',9.5,'Range',[295 350],'nPoints',2048,'Harmonic',0);
cases{end+1} = mk('hg_strain_3nuc_perturb2', SysHG, ExpHG, struct('GridSize',[31 3],'Method','perturb2'));

% Cu(II) with one nitrogen: correlated and anticorrelated g/A strain.  A_par is
% large enough that first and second order differ visibly.
SysCu = struct('S',1/2,'g',[2.05 2.05 2.25],'Nucs','63Cu,14N', ...
  'A',[40 40 480; 38 38 45],'gStrain',[0.004 0.004 0.02],'AStrain',[8 8 40],'lw',0.3);
ExpCu = struct('mwFreq',9.5,'Range',[255 355],'nPoints',2048,'Harmonic',1);
for corr = [1 -1]
  SysCu.gAStrainCorr = corr;
  tag = 'corr'; if corr < 0, tag = 'anticorr'; end
  for m = {'perturb1','perturb2'}
    cases{end+1} = mk(sprintf('cu_gastrain_%s_%s',tag,m{1}), SysCu, ExpCu, ...
                      struct('GridSize',[31 4],'Method',m{1})); %#ok<AGROW>
  end
end

% AStrain alone (no gStrain), axial grid
SysA = struct('S',1/2,'g',[2.05 2.05 2.25],'Nucs','63Cu','A',[40 40 480], ...
  'AStrain',[10 10 60],'lw',0.2);
cases{end+1} = mk('cu_astrain_perturb2', SysA, ExpCu, struct('GridSize',[31 4],'Method','perturb2'));

script_dir = fileparts(mfilename('fullpath'));
save(fullfile(script_dir,'ref_pepper_perturb_strain.mat'),'cases','-v7');
fprintf('Done: %d cases\n',numel(cases));

function c = mk(name,Sys,Exp,Opt)
  Opt.Verbosity = 0;
  fprintf('  %s\n', name);
  t0 = tic;
  [B,spc] = pepper(Sys,Exp,Opt);
  c = struct('name',name,'Sys',Sys,'Exp',Exp,'Opt',Opt,'B',B,'spc',spc, ...
             'matlab_seconds',toc(t0));
end
