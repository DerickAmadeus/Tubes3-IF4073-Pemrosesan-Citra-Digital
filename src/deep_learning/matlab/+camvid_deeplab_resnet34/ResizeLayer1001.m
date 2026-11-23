classdef ResizeLayer1001 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.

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
        % Specify the path to the class that will be used for codegen
        function name = matlabCodegenRedirect(~)
            name = 'camvid_deeplab_resnet34.coder.ResizeLayer1001';
        end
    end


    methods
        function this = ResizeLayer1001(name)
            this.Name = name;
            this.OutputNames = {'x_decoder_up_Resize_'};
        end

        function [x_decoder_up_Resize_] = predict(this, x_decoder_aspp_as_29)
            if isdlarray(x_decoder_aspp_as_29)
                x_decoder_aspp_as_29 = stripdims(x_decoder_aspp_as_29);
            end
            x_decoder_aspp_as_29NumDims = 4;
            x_decoder_aspp_as_29 = camvid_deeplab_resnet34.ops.permuteInputVar(x_decoder_aspp_as_29, [4 3 1 2], 4);

            [x_decoder_up_Resize_, x_decoder_up_Resize_NumDims] = ResizeGraph1002(this, x_decoder_aspp_as_29, x_decoder_aspp_as_29NumDims, false);
            x_decoder_up_Resize_ = camvid_deeplab_resnet34.ops.permuteOutputVar(x_decoder_up_Resize_, [3 4 2 1], 4);

            x_decoder_up_Resize_ = dlarray(single(x_decoder_up_Resize_), 'SSCB');
        end

        function [x_decoder_up_Resize_] = forward(this, x_decoder_aspp_as_29)
            if isdlarray(x_decoder_aspp_as_29)
                x_decoder_aspp_as_29 = stripdims(x_decoder_aspp_as_29);
            end
            x_decoder_aspp_as_29NumDims = 4;
            x_decoder_aspp_as_29 = camvid_deeplab_resnet34.ops.permuteInputVar(x_decoder_aspp_as_29, [4 3 1 2], 4);

            [x_decoder_up_Resize_, x_decoder_up_Resize_NumDims] = ResizeGraph1002(this, x_decoder_aspp_as_29, x_decoder_aspp_as_29NumDims, true);
            x_decoder_up_Resize_ = camvid_deeplab_resnet34.ops.permuteOutputVar(x_decoder_up_Resize_, [3 4 2 1], 4);

            x_decoder_up_Resize_ = dlarray(single(x_decoder_up_Resize_), 'SSCB');
        end

        function [x_decoder_up_Resize_, x_decoder_up_Resize_NumDims1007] = ResizeGraph1002(this, x_decoder_aspp_as_29, x_decoder_aspp_as_29NumDims, Training)

            % Execute the operators:
            % PLACEHOLDER FUNCTION FOR UNSUPPORTED OPERATOR (Resize):
            % "Resize" has following attributes:
            % "coordinate_transformation_mode" of "STRING" type; Value stored in "this.Vars.Resizecoordinate_transformation_mode1003"; Number of dimensions stored in "this.NumDims.Resizecoordinate_transformation_mode1003".
            % "cubic_coeff_a" of "FLOAT" type; Value stored in "this.Vars.Resizecubic_coeff_a1004"; Number of dimensions stored in "this.NumDims.Resizecubic_coeff_a1004".
            % "mode" of "STRING" type; Value stored in "this.Vars.Resizemode1005"; Number of dimensions stored in "this.NumDims.Resizemode1005".
            % "nearest_mode" of "STRING" type; Value stored in "this.Vars.Resizenearest_mode1006"; Number of dimensions stored in "this.NumDims.Resizenearest_mode1006".
            [x_decoder_up_Resize_, x_decoder_up_Resize_NumDims] = camvid_deeplab_resnet34.ops.onnxResize(x_decoder_aspp_as_29, this.Vars.x_decoder_up_Constan, this.Vars.x_decoder_up_Const_1, x_decoder_aspp_as_29NumDims, this.NumDims.x_decoder_up_Constan, this.NumDims.x_decoder_up_Const_1, this.Vars.Resizecoordinate_transformation_mode1003, this.Vars.Resizecubic_coeff_a1004, this.Vars.Resizemode1005, this.Vars.Resizenearest_mode1006, this.NumDims.Resizecoordinate_transformation_mode1003, this.NumDims.Resizecubic_coeff_a1004, this.NumDims.Resizemode1005, this.NumDims.Resizenearest_mode1006);

            % Set graph output arguments
            x_decoder_up_Resize_NumDims1007 = x_decoder_up_Resize_NumDims;

        end

    end

end