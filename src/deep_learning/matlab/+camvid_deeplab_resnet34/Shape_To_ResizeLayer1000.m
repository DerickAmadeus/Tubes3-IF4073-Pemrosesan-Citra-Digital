classdef Shape_To_ResizeLayer1000 < nnet.layer.Layer & nnet.layer.Formattable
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
            name = 'camvid_deeplab_resnet34.coder.Shape_To_ResizeLayer1000';
        end
    end


    methods
        function this = Shape_To_ResizeLayer1000(name)
            this.Name = name;
            this.OutputNames = {'x_decoder_aspp_as_19'};
        end

        function [x_decoder_aspp_as_19] = predict(this, x_decoder_aspp_as_24)
            if isdlarray(x_decoder_aspp_as_24)
                x_decoder_aspp_as_24 = stripdims(x_decoder_aspp_as_24);
            end
            x_decoder_aspp_as_24NumDims = 4;
            x_decoder_aspp_as_24 = camvid_deeplab_resnet34.ops.permuteInputVar(x_decoder_aspp_as_24, [4 3 1 2], 4);

            [x_decoder_aspp_as_19, x_decoder_aspp_as_19NumDims] = Shape_To_ResizeGraph1000(this, x_decoder_aspp_as_24, x_decoder_aspp_as_24NumDims, false);
            x_decoder_aspp_as_19 = camvid_deeplab_resnet34.ops.permuteOutputVar(x_decoder_aspp_as_19, [3 4 2 1], 4);

            x_decoder_aspp_as_19 = dlarray(single(x_decoder_aspp_as_19), 'SSCB');
        end

        function [x_decoder_aspp_as_19] = forward(this, x_decoder_aspp_as_24)
            if isdlarray(x_decoder_aspp_as_24)
                x_decoder_aspp_as_24 = stripdims(x_decoder_aspp_as_24);
            end
            x_decoder_aspp_as_24NumDims = 4;
            x_decoder_aspp_as_24 = camvid_deeplab_resnet34.ops.permuteInputVar(x_decoder_aspp_as_24, [4 3 1 2], 4);

            [x_decoder_aspp_as_19, x_decoder_aspp_as_19NumDims] = Shape_To_ResizeGraph1000(this, x_decoder_aspp_as_24, x_decoder_aspp_as_24NumDims, true);
            x_decoder_aspp_as_19 = camvid_deeplab_resnet34.ops.permuteOutputVar(x_decoder_aspp_as_19, [3 4 2 1], 4);

            x_decoder_aspp_as_19 = dlarray(single(x_decoder_aspp_as_19), 'SSCB');
        end

        function [x_decoder_aspp_as_19, x_decoder_aspp_as_19NumDims1001] = Shape_To_ResizeGraph1000(this, x_decoder_aspp_as_24, x_decoder_aspp_as_24NumDims, Training)

            % Execute the operators:
            % Shape:
            [x_decoder_aspp_as_20, x_decoder_aspp_as_20NumDims] = camvid_deeplab_resnet34.ops.onnxShape(x_decoder_aspp_as_24, x_decoder_aspp_as_24NumDims, 0, x_decoder_aspp_as_24NumDims+1);

            % Slice:
            [Indices, x_decoder_aspp_as_21NumDims] = camvid_deeplab_resnet34.ops.prepareSliceArgs(x_decoder_aspp_as_20, this.Vars.x_decoder_aspp_as_13, this.Vars.x_decoder_aspp_as_14, this.Vars.x_decoder_aspp_as_18, '', x_decoder_aspp_as_20NumDims);
            x_decoder_aspp_as_21 = x_decoder_aspp_as_20(Indices{:});

            % Concat:
            [x_decoder_aspp_as_12, x_decoder_aspp_as_12NumDims] = camvid_deeplab_resnet34.ops.onnxConcat(0, {x_decoder_aspp_as_21, this.Vars.x_decoder_aspp_as_15}, [x_decoder_aspp_as_21NumDims, this.NumDims.x_decoder_aspp_as_15]);

            % Resize:
            [DLTScales, DLTSizes, dataFormat, Method, GeometricTransformMode, NearestRoundingMode, x_decoder_aspp_as_19NumDims] = camvid_deeplab_resnet34.ops.prepareResize11Args(this.Vars.x_decoder_aspp_as_16, this.Vars.x_decoder_aspp_as_17, x_decoder_aspp_as_12, "asymmetric", "nearest", "floor", x_decoder_aspp_as_24NumDims);
            if isempty(DLTScales)
                x_decoder_aspp_as_19 = dlresize(x_decoder_aspp_as_24, 'OutputSize', DLTSizes, 'DataFormat', dataFormat, 'Method', Method, 'GeometricTransformMode', GeometricTransformMode, 'NearestRoundingMode', NearestRoundingMode);
            else
                x_decoder_aspp_as_19 = dlresize(x_decoder_aspp_as_24, 'Scale', DLTScales, 'DataFormat', dataFormat, 'Method', Method, 'GeometricTransformMode', GeometricTransformMode, 'NearestRoundingMode', NearestRoundingMode);
            end

            % Set graph output arguments
            x_decoder_aspp_as_19NumDims1001 = x_decoder_aspp_as_19NumDims;

        end

    end

end