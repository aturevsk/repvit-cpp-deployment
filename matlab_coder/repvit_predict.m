function out = repvit_predict(in) %#codegen
% REPVIT_PREDICT  Run RepVIT-M1.5 inference
%   out = repvit_predict(in) takes a 1x3x224x224 single array and returns
%   a 1x1000 single array of class logits.
%
%   Uses MATLAB Coder Support Package for PyTorch to load and run the model.

persistent model;
if isempty(model)
    model = loadPyTorchExportedProgram('/Users/arkadiyturevskiy/Documents/Claude/Coder_Models/Easy/repvit.pt2');
end

out = invoke(model, in);
end
