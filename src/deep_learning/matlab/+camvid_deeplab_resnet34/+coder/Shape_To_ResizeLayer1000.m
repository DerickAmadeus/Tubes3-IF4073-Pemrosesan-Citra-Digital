classdef Shape_To_ResizeLayer1000 < nnet.layer.Layer & nnet.layer.Formattable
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
            this_cg = camvid_deeplab_resnet34.coder.Shape_To_ResizeLayer1000(mlInstance);
        end
        function this_ml = matlabCodegenFromRedirected(cgInstance)
            this_ml = camvid_deeplab_resnet34.Shape_To_ResizeLayer1000(cgInstance.Name);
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
        function this = Shape_To_ResizeLayer1000(mlInstance)
            this.Name = mlInstance.Name;
            this.OutputNames = {'x_decoder_aspp_as_19'};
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

        function [x_decoder_aspp_as_19] = predict(this, x_decoder_aspp_as_24__)
            if isdlarray(x_decoder_aspp_as_24__)
                x_decoder_aspp_as_24_ = stripdims(x_decoder_aspp_as_24__);
            else
                x_decoder_aspp_as_24_ = x_decoder_aspp_as_24__;
            end
            x_decoder_aspp_as_24NumDims = 4;
            x_decoder_aspp_as_24 = camvid_deeplab_resnet34.coder.ops.permuteInputVar(x_decoder_aspp_as_24_, [4 3 1 2], 4);

            [x_decoder_aspp_as_19__, x_decoder_aspp_as_19NumDims__] = Shape_To_ResizeGraph1000(this, x_decoder_aspp_as_24, x_decoder_aspp_as_24NumDims, false);
            x_decoder_aspp_as_19_ = camvid_deeplab_resnet34.coder.ops.permuteOutputVar(x_decoder_aspp_as_19__, [3 4 2 1], 4);

            x_decoder_aspp_as_19 = dlarray(single(x_decoder_aspp_as_19_), 'SSCB');
        end

        function [x_decoder_aspp_as_19, x_decoder_aspp_as_19NumDims1001] = Shape_To_ResizeGraph1000(this, x_decoder_aspp_as_24, x_decoder_aspp_as_24NumDims, Training)

            % Execute the operators:
            % Shape:
            [x_decoder_aspp_as_20, x_decoder_aspp_as_20NumDims] = camvid_deeplab_resnet34.coder.ops.onnxShape(x_decoder_aspp_as_24, coder.const(x_decoder_aspp_as_24NumDims), 0, coder.const(x_decoder_aspp_as_24NumDims)+1);

            % Slice:
            [indices1000, x_decoder_aspp_as_21NumDims] = camvid_deeplab_resnet34.coder.ops.prepareSliceArgs(x_decoder_aspp_as_20, this.Vars.x_decoder_aspp_as_13, this.Vars.x_decoder_aspp_as_14, this.Vars.x_decoder_aspp_as_18, '', coder.const(x_decoder_aspp_as_20NumDims));
            x_decoder_aspp_as_21 = x_decoder_aspp_as_20(indices1000{:});

            % Concat:
            [x_decoder_aspp_as_12, x_decoder_aspp_as_12NumDims] = camvid_deeplab_resnet34.coder.ops.onnxConcat(0, {x_decoder_aspp_as_21, this.Vars.x_decoder_aspp_as_15}, [coder.const(x_decoder_aspp_as_21NumDims), this.NumDims.x_decoder_aspp_as_15]);

            % Resize:
            [DLTScales1001, DLTSizes1002, dataFormat1003, Method1004, GeometricTransformMode1005, NearestRoundingMode1006, x_decoder_aspp_as_19NumDims] = camvid_deeplab_resnet34.coder.ops.prepareResize11Args(this.Vars.x_decoder_aspp_as_16, this.Vars.x_decoder_aspp_as_17, x_decoder_aspp_as_12, "asymmetric", "nearest", "floor", coder.const(x_decoder_aspp_as_24NumDims));
            X1007 = dlarray(single(camvid_deeplab_resnet34.coder.ops.extractIfDlarray(x_decoder_aspp_as_24)));
            if isempty(DLTScales1001)
                Y1008 = dlresize(X1007, 'OutputSize', DLTSizes1002(1:end-1), 'DataFormat', dataFormat1003, 'Method', Method1004, 'GeometricTransformMode', GeometricTransformMode1005, 'NearestRoundingMode', NearestRoundingMode1006);
            else
                Y1008 = dlresize(X1007, 'Scale', DLTScales1001(1:end-1), 'DataFormat', dataFormat1003, 'Method', Method1004, 'GeometricTransformMode', GeometricTransformMode1005, 'NearestRoundingMode', NearestRoundingMode1006);
            end
            x_decoder_aspp_as_19 = camvid_deeplab_resnet34.coder.ops.extractIfDlarray(Y1008);

            % Set graph output arguments
            x_decoder_aspp_as_19NumDims1001 = coder.const(x_decoder_aspp_as_19NumDims);

        end

    end

end