classdef ResizeLayer1002 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.
    %#codegen

    %#ok<*PROPLC>
    %#ok<*NBRAK>
    %#ok<*INUSL>
    %#ok<*VARARG>
    properties (Learnable)
    end

    properties (State)
    end

    properties
        Vars
        NumDims
    end

    methods(Static, Hidden)
        % Specify the properties of the class that will not be modified
        % after the first assignment.
        function p = matlabCodegenNontunableProperties(~)
            p = {
                % Constants, i.e., Vars, NumDims and all learnables and states
                'Vars'
                'NumDims'
                };
        end
    end


    methods(Static, Hidden)
        % Instantiate a codegenable layer instance from a MATLAB layer instance
        function this_cg = matlabCodegenToRedirected(mlInstance)
            this_cg = camvid_deeplab_resnet34.coder.ResizeLayer1002(mlInstance);
        end
        function this_ml = matlabCodegenFromRedirected(cgInstance)
            this_ml = camvid_deeplab_resnet34.ResizeLayer1002(cgInstance.Name);
            if isstruct(cgInstance.Vars)
                names = fieldnames(cgInstance.Vars);
                for i=1:numel(names)
                    fieldname = names{i};
                    this_ml.Vars.(fieldname) = dlarray(cgInstance.Vars.(fieldname));
                end
            else
                this_ml.Vars = [];
            end
            this_ml.NumDims = cgInstance.NumDims;
        end
    end

    methods
        function this = ResizeLayer1002(mlInstance)
            this.Name = mlInstance.Name;
            this.OutputNames = {'output_mask'};
            if isstruct(mlInstance.Vars)
                names = fieldnames(mlInstance.Vars);
                for i=1:numel(names)
                    fieldname = names{i};
                    this.Vars.(fieldname) = camvid_deeplab_resnet34.coder.ops.extractIfDlarray(mlInstance.Vars.(fieldname));
                end
            else
                this.Vars = [];
            end

            this.NumDims = mlInstance.NumDims;
        end

        function [output_mask] = predict(this, x_segmentation_head___)
            if isdlarray(x_segmentation_head___)
                x_segmentation_head__ = stripdims(x_segmentation_head___);
            else
                x_segmentation_head__ = x_segmentation_head___;
            end
            x_segmentation_head_NumDims = 4;
            x_segmentation_head_ = camvid_deeplab_resnet34.coder.ops.permuteInputVar(x_segmentation_head__, [4 3 1 2], 4);

            [output_mask__, output_maskNumDims__] = ResizeGraph1008(this, x_segmentation_head_, x_segmentation_head_NumDims, false);
            output_mask_ = camvid_deeplab_resnet34.coder.ops.permuteOutputVar(output_mask__, [3 4 2 1], 4);

            output_mask = dlarray(single(output_mask_), 'SSCB');
        end

        function [output_mask, output_maskNumDims1013] = ResizeGraph1008(this, x_segmentation_head_, x_segmentation_head_NumDims, Training)

            % Execute the operators:
            % PLACEHOLDER FUNCTION FOR UNSUPPORTED OPERATOR (Resize):
            % "Resize" has following attributes:
            % "coordinate_transformation_mode" of "STRING" type; Value stored in "this.Vars.Resizecoordinate_transformation_mode1009"; Number of dimensions stored in "this.NumDims.Resizecoordinate_transformation_mode1009".
            % "cubic_coeff_a" of "FLOAT" type; Value stored in "this.Vars.Resizecubic_coeff_a1010"; Number of dimensions stored in "this.NumDims.Resizecubic_coeff_a1010".
            % "mode" of "STRING" type; Value stored in "this.Vars.Resizemode1011"; Number of dimensions stored in "this.NumDims.Resizemode1011".
            % "nearest_mode" of "STRING" type; Value stored in "this.Vars.Resizenearest_mode1012"; Number of dimensions stored in "this.NumDims.Resizenearest_mode1012".
            [output_mask, output_maskNumDims] = camvid_deeplab_resnet34.coder.ops.onnxResize(x_segmentation_head_, this.Vars.x_segmentation_hea_1, this.Vars.x_segmentation_hea_2, coder.const(x_segmentation_head_NumDims), this.NumDims.x_segmentation_hea_1, this.NumDims.x_segmentation_hea_2, this.Vars.Resizecoordinate_transformation_mode1009, this.Vars.Resizecubic_coeff_a1010, this.Vars.Resizemode1011, this.Vars.Resizenearest_mode1012, this.NumDims.Resizecoordinate_transformation_mode1009, this.NumDims.Resizecubic_coeff_a1010, this.NumDims.Resizemode1011, this.NumDims.Resizenearest_mode1012);

            % Set graph output arguments
            output_maskNumDims1013 = coder.const(output_maskNumDims);

        end

    end

end