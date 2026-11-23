classdef ResizeLayer1002 < nnet.layer.Layer & nnet.layer.Formattable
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
            name = 'camvid_deeplab_resnet34.coder.ResizeLayer1002';
        end
    end


    methods
        function this = ResizeLayer1002(name)
            this.Name = name;
            this.OutputNames = {'output_mask'};
        end

        function [output_mask] = predict(this, x_segmentation_head_)
            if isdlarray(x_segmentation_head_)
                x_segmentation_head_ = stripdims(x_segmentation_head_);
            end
            x_segmentation_head_NumDims = 4;
            x_segmentation_head_ = camvid_deeplab_resnet34.ops.permuteInputVar(x_segmentation_head_, [4 3 1 2], 4);

            [output_mask, output_maskNumDims] = ResizeGraph1008(this, x_segmentation_head_, x_segmentation_head_NumDims, false);
            output_mask = camvid_deeplab_resnet34.ops.permuteOutputVar(output_mask, [3 4 2 1], 4);

            output_mask = dlarray(single(output_mask), 'SSCB');
        end

        function [output_mask] = forward(this, x_segmentation_head_)
            if isdlarray(x_segmentation_head_)
                x_segmentation_head_ = stripdims(x_segmentation_head_);
            end
            x_segmentation_head_NumDims = 4;
            x_segmentation_head_ = camvid_deeplab_resnet34.ops.permuteInputVar(x_segmentation_head_, [4 3 1 2], 4);

            [output_mask, output_maskNumDims] = ResizeGraph1008(this, x_segmentation_head_, x_segmentation_head_NumDims, true);
            output_mask = camvid_deeplab_resnet34.ops.permuteOutputVar(output_mask, [3 4 2 1], 4);

            output_mask = dlarray(single(output_mask), 'SSCB');
        end

        function [output_mask, output_maskNumDims1013] = ResizeGraph1008(this, x_segmentation_head_, x_segmentation_head_NumDims, Training)

            % Execute the operators:
            % PLACEHOLDER FUNCTION FOR UNSUPPORTED OPERATOR (Resize):
            % "Resize" has following attributes:
            % "coordinate_transformation_mode" of "STRING" type; Value stored in "this.Vars.Resizecoordinate_transformation_mode1009"; Number of dimensions stored in "this.NumDims.Resizecoordinate_transformation_mode1009".
            % "cubic_coeff_a" of "FLOAT" type; Value stored in "this.Vars.Resizecubic_coeff_a1010"; Number of dimensions stored in "this.NumDims.Resizecubic_coeff_a1010".
            % "mode" of "STRING" type; Value stored in "this.Vars.Resizemode1011"; Number of dimensions stored in "this.NumDims.Resizemode1011".
            % "nearest_mode" of "STRING" type; Value stored in "this.Vars.Resizenearest_mode1012"; Number of dimensions stored in "this.NumDims.Resizenearest_mode1012".
            [output_mask, output_maskNumDims] = camvid_deeplab_resnet34.ops.onnxResize(x_segmentation_head_, this.Vars.x_segmentation_hea_1, this.Vars.x_segmentation_hea_2, x_segmentation_head_NumDims, this.NumDims.x_segmentation_hea_1, this.NumDims.x_segmentation_hea_2, this.Vars.Resizecoordinate_transformation_mode1009, this.Vars.Resizecubic_coeff_a1010, this.Vars.Resizemode1011, this.Vars.Resizenearest_mode1012, this.NumDims.Resizecoordinate_transformation_mode1009, this.NumDims.Resizecubic_coeff_a1010, this.NumDims.Resizemode1011, this.NumDims.Resizenearest_mode1012);

            % Set graph output arguments
            output_maskNumDims1013 = output_maskNumDims;

        end

    end

end