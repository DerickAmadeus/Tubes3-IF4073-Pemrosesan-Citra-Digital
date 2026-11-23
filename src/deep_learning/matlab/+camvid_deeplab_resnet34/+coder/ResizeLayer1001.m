classdef ResizeLayer1001 < nnet.layer.Layer & nnet.layer.Formattable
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
            this_cg = camvid_deeplab_resnet34.coder.ResizeLayer1001(mlInstance);
        end
        function this_ml = matlabCodegenFromRedirected(cgInstance)
            this_ml = camvid_deeplab_resnet34.ResizeLayer1001(cgInstance.Name);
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
        function this = ResizeLayer1001(mlInstance)
            this.Name = mlInstance.Name;
            this.OutputNames = {'x_decoder_up_Resize_'};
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

        function [x_decoder_up_Resize_] = predict(this, x_decoder_aspp_as_29__)
            if isdlarray(x_decoder_aspp_as_29__)
                x_decoder_aspp_as_29_ = stripdims(x_decoder_aspp_as_29__);
            else
                x_decoder_aspp_as_29_ = x_decoder_aspp_as_29__;
            end
            x_decoder_aspp_as_29NumDims = 4;
            x_decoder_aspp_as_29 = camvid_deeplab_resnet34.coder.ops.permuteInputVar(x_decoder_aspp_as_29_, [4 3 1 2], 4);

            [x_decoder_up_Resize___, x_decoder_up_Resize_NumDims__] = ResizeGraph1002(this, x_decoder_aspp_as_29, x_decoder_aspp_as_29NumDims, false);
            x_decoder_up_Resize__ = camvid_deeplab_resnet34.coder.ops.permuteOutputVar(x_decoder_up_Resize___, [3 4 2 1], 4);

            x_decoder_up_Resize_ = dlarray(single(x_decoder_up_Resize__), 'SSCB');
        end

        function [x_decoder_up_Resize_, x_decoder_up_Resize_NumDims1007] = ResizeGraph1002(this, x_decoder_aspp_as_29, x_decoder_aspp_as_29NumDims, Training)

            % Execute the operators:
            % PLACEHOLDER FUNCTION FOR UNSUPPORTED OPERATOR (Resize):
            % "Resize" has following attributes:
            % "coordinate_transformation_mode" of "STRING" type; Value stored in "this.Vars.Resizecoordinate_transformation_mode1003"; Number of dimensions stored in "this.NumDims.Resizecoordinate_transformation_mode1003".
            % "cubic_coeff_a" of "FLOAT" type; Value stored in "this.Vars.Resizecubic_coeff_a1004"; Number of dimensions stored in "this.NumDims.Resizecubic_coeff_a1004".
            % "mode" of "STRING" type; Value stored in "this.Vars.Resizemode1005"; Number of dimensions stored in "this.NumDims.Resizemode1005".
            % "nearest_mode" of "STRING" type; Value stored in "this.Vars.Resizenearest_mode1006"; Number of dimensions stored in "this.NumDims.Resizenearest_mode1006".
            [x_decoder_up_Resize_, x_decoder_up_Resize_NumDims] = camvid_deeplab_resnet34.coder.ops.onnxResize(x_decoder_aspp_as_29, this.Vars.x_decoder_up_Constan, this.Vars.x_decoder_up_Const_1, coder.const(x_decoder_aspp_as_29NumDims), this.NumDims.x_decoder_up_Constan, this.NumDims.x_decoder_up_Const_1, this.Vars.Resizecoordinate_transformation_mode1003, this.Vars.Resizecubic_coeff_a1004, this.Vars.Resizemode1005, this.Vars.Resizenearest_mode1006, this.NumDims.Resizecoordinate_transformation_mode1003, this.NumDims.Resizecubic_coeff_a1004, this.NumDims.Resizemode1005, this.NumDims.Resizenearest_mode1006);

            % Set graph output arguments
            x_decoder_up_Resize_NumDims1007 = coder.const(x_decoder_up_Resize_NumDims);

        end

    end

end