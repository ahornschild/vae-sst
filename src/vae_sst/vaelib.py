import numpy as np
import torch
import torch.nn as nn

##############################################################################################################################################################
def get_output_dim(input_dim, kernel_size=(3,3), stride=(1,1), padding=(0,0), dilation=(1,1)):
    """
    Calculates the output size of a convolutional layer given the input size, kernel size, stride, padding and dilation.

    Parameters:
        input_dim (int): The size of the input data.
        kernel_size (int): The size of the kernel (filter).
        stride (int, optional): The stride of the convolution. Defaults to 1.
        padding (int, optional): The amount of padding applied to the input. Defaults to 0.
        dilation (int, optional): The spacing between kernel elements. Defaults to 1.

    Returns:
        int: The size of the output data.
    """
    if stride is None:
        stride = kernel_size
    return tuple((i + 2*p - d*(k-1)-1)//s + 1 for i, k, s, p, d in zip(input_dim, kernel_size, stride, padding, dilation))

def get_transposed_output_dim(input_dim, kernel_size=(3,3), stride=(1,1), padding=(0,0), dilation=(1,1), output_padding=(0,0)):
    """
    Ausgabegröße einer transponierten Faltung (ConvTranspose2d):
    out = (in - 1)*stride - 2*padding + dilation*(kernel - 1) + output_padding + 1
    """
    return tuple((i - 1)*s - 2*p + d*(k - 1) + op + 1
                 for i, k, s, p, d, op in zip(input_dim, kernel_size, stride, padding, dilation, output_padding))

###############################################################################
def get_activation_layer(activation_type):
    """
    Returns a PyTorch activation layer based on the given activation type.

    Args:
        activation_type (str): The type of activation layer to create.
        Must be one of "relu", "leaky_relu", "sigmoid", "tanh", or "silu".

    Returns:
        torch.nn.Module: The activation layer corresponding to the given activation type.

    Raises:
        ValueError: If the activation type is not supported.
    """
    if activation_type.lower() == "identity":
        return nn.Identity()
    elif activation_type.lower() == "relu":
        return nn.ReLU()
    elif activation_type.lower() == "leaky_relu":
        return nn.LeakyReLU()
    elif activation_type.lower() == "sigmoid":
        return nn.Sigmoid()
    elif activation_type.lower() == "tanh":
        return nn.Tanh()
    elif activation_type.lower() == "silu":
        return nn.SiLU()
    elif activation_type.lower() == "softplus":
        return nn.Softplus()
    else:
        raise ValueError(f"Unsupported activation type: {activation_type}")

###############################################################################
def get_pooling_layer(pooling_type, pooling_size= None,
                      pooling_kwargs={"kernel_size":(2,2), "stride":None, "padding":(0,0), "dilation":(1,1)} ):
    """
    Returns a pooling layer based on the given pooling type and and pooling parameters.

    Args:
        pooling_type (str): The type of pooling to be used. Can be either 'MaxPool', 'AvgPool', 'AdaptiveMaxPool', or 'AdaptiveAvgPool'.
        pooling_size (tuple, optional): The size of the pooling window. Only used if pooling_type is 'AdaptiveMaxPool' or 'AdaptiveAvgPool'. Defaults to None.
        pooling_kwargs (dict): Dictionary containing the pooling parameters based on the pooling type.

    Returns:
        nn.MaxPool2d or nn.AvgPool2d or nn.AdaptiveMaxPool2d or nn.AdaptiveAvgPool2d: The pooling layer based on the given pooling type.

    Raises:
        ValueError: If the pooling type is unknown.
    """
    if pooling_type == "MaxPool":
        return nn.MaxPool2d(**pooling_kwargs)
    if pooling_type == "AvgPool":
        return nn.AvgPool2d(kernel_size=pooling_kwargs["kernel_size"],stride=pooling_kwargs["stride"],padding=pooling_kwargs["padding"])
    if pooling_type=="AdaptiveMaxPool":
        if pooling_size is None:
            raise ValueError("pooling_size must be specified for AdaptiveMaxPool")
        return nn.AdaptiveMaxPool2d(output_size=pooling_size)
    if pooling_type=="AdaptiveAvgPool":
        if pooling_size is None:
            raise ValueError("pooling_size must be specified for AdaptiveAvgPool")
        return nn.AdaptiveAvgPool2d(output_size=pooling_size)
    else:
        raise ValueError(f"Unknown pooling type: {pooling_type}")

##############################################################################################################################################################
##############################################################################################################################################################
#
## BUILDING BLOCKS: Convolution Block, Deconvolution Block, Dense Block and Latent Block
#
##############################################################################################################################################################
##############################################################################################################################################################


###############################################################################
### Convolution Block:
###############################################################################

class ConvolutionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation="relu",
                 kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), dilation=(1, 1),
                 use_batchnorm=True, use_dropout=False, dropout_prob=0.2,
                 pooling=None, pooling_size=None,
                 pooling_kernel=(2,2), pooling_stride=None, pooling_padding=(0,0), pooling_dilation=(1,1)
                 ):
        """
        Initialize the ConvolutionBlock with specified parameters and set up the activation, convolution, batch normalization, dropout, and pooling layers based on the input parameters.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            activation (str, optional): Activation function to be used. Defaults to "relu".
            kernel_size (tuple, optional): Size of the convolutional kernel. Defaults to (3, 3).
            stride (tuple, optional): Stride of the convolution operation. Defaults to (1, 1).
            padding (tuple, optional): Padding applied to the input during convolution. Defaults to (1, 1).
            dilation (tuple, optional): Spacing between kernel elements. Defaults to (1, 1).
            use_batchnorm (bool, optional): Flag to use batch normalization. Defaults to True.
            use_dropout (bool, optional): Flag to use dropout. Defaults to True.
            dropout_prob (float, optional): Probability of an element to be zeroed. Defaults to 0.2.
            pooling (str, optional): Type of pooling layer. Defaults to "MaxPool". None means no pooling layer is applied.
            pooling_size (tuple, optional): Size of the pooling window. Defaults to None. (Only used for'AdaptiveMaxPool' or 'AdaptiveAvgPool')
            pooling_kernel (tuple, optional): Size of the pooling kernel. Defaults to (2, 2).
            pooling_stride (tuple, optional): Stride of the pooling operation. Defaults to None.
            pooling_padding (tuple, optional): Padding applied to the pooling operation. Defaults to (0, 0).
            pooling_dilation (tuple, optional): Spacing between kernel elements in pooling. Defaults to (1, 1).

        Returns:
            None
        """
        super(ConvolutionBlock, self).__init__()
        self.out_channels = out_channels

        ### activation layer:
        self.activation_layer = get_activation_layer(activation)
        ### convolution layer:
        self.conv_kwargs = {"kernel_size": kernel_size, "stride": stride, "padding": padding, "dilation": dilation}
        self.convolution_layer = nn.Conv2d(in_channels, out_channels, bias=True, **self.conv_kwargs)
        ### batch normalization layer:
        if use_batchnorm:
            self.batchnorm_layer = nn.BatchNorm2d(out_channels)
        ### dropout layer:
        if use_dropout:
            self.dropout_prob = dropout_prob
            self.dropout_layer = nn.Dropout(p=self.dropout_prob)
        ### pooling layer:
        self.pooling = pooling
        if self.pooling is not None:
            self.pooling_size = pooling_size
            self.pooling_kwargs = {"kernel_size": pooling_kernel, "stride": pooling_stride, "padding": pooling_padding, "dilation": pooling_dilation}
            self.pooling_layer = get_pooling_layer(pooling, pooling_kwargs=self.pooling_kwargs,pooling_size=self.pooling_size)

    def output_dim(self, input_dim):
        """
        Calculate the output dimensions based on the input dimensions by applying the ConvolutionBlock.

        Parameters:
            input_dim (tuple): The input dimensions of the tensor.

        Returns:
            tuple: The output dimensions after applying convolutional and pooling layers.
        """
        output_dim = (self.out_channels,*get_output_dim(input_dim[1:], **self.conv_kwargs))
        if hasattr(self, "pooling_layer"):
            if "Adaptive" in self.pooling:
                output_dim = (output_dim[0],self.pooling_size[0],self.pooling_size[1])
            else:
                output_dim = (output_dim[0],*get_output_dim(output_dim[1:], **self.pooling_kwargs))
        return output_dim

    def forward(self, x):
        """
        Forward pass through the ConvolutionBlock.

        Parameters:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after passing through the convolution, activation, batch normalization (if applicable), dropout (if applicable), and pooling (if applicable) layers.
        """
        x = self.convolution_layer(x)
        if hasattr(self, "batchnorm_layer"):
            x = self.batchnorm_layer(x)
        x = self.activation_layer(x)
        if hasattr(self, "pooling_layer"):
            x = self.pooling_layer(x)
        if hasattr(self, "dropout_layer"):
            x = self.dropout_layer(x)
        return x

###############################################################################
### Deconvolution Block:
###############################################################################

class DeconvolutionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation="relu",
                 kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), dilation=(1, 1),
                 use_batchnorm=True, use_dropout=False, dropout_prob=0.2,
                 use_upsample=False, upsample_mode="nearest",upsample_size=None,upsample_factor=(2,2)
                 ):
        """
        Initialize the DeconvolutionBlock class.

        Args:
            in_channels (int): The number of input channels.
            out_channels (int): The number of output channels.
            activation (str, optional): The activation function to use. Defaults to "relu".
            kernel_size (tuple, optional): The kernel size for the convolution. Defaults to (3, 3).
            stride (tuple, optional): The stride for the convolution. Defaults to (1, 1).
            padding (tuple, optional): The padding for the convolution. Defaults to (1, 1).
            dilation (tuple, optional): The dilation for the convolution. Defaults to (1, 1).
            use_batchnorm (bool, optional): Whether to use batch normalization. Defaults to True.
            use_dropout (bool, optional): Whether to use dropout. Defaults to True.
            dropout_prob (float, optional): The dropout probability. Defaults to 0.2.
            use_upsample (bool, optional): Whether to use upsampling. Defaults to True.
            upsample_mode (str, optional): The mode for upsampling. Defaults to "nearest".
            upsample_size (tuple or None, optional): The size for upsampling. Defaults to None.
            upsample_factor (tuple, optional): The factor for upsampling. Defaults to (2, 2).

        Returns:
            None
        """
        super(DeconvolutionBlock, self).__init__()
        self.out_channels = out_channels

        ### activation layer:
        self.activation_layer = get_activation_layer(activation)
        ### deconvolution layer:
        self.deconv_kwargs = {"kernel_size": kernel_size, "stride": stride, "padding": padding, "dilation": dilation}
        self.deconvolution_layer = nn.ConvTranspose2d(in_channels, out_channels, bias=True, **self.deconv_kwargs)
        ### batch normalization layer:
        if use_batchnorm:
            self.batchnorm_layer = nn.BatchNorm2d(self.out_channels)
        ### dropout layer:
        if use_dropout:
            self.dropout_prob = dropout_prob
            self.dropout_layer = nn.Dropout(p=self.dropout_prob)
        ### upsample layer:
        if use_upsample:
            self.upsample_scaling = True if upsample_size is None else False
            if self.upsample_scaling:
                self.upsample_kwargs = {"mode":upsample_mode, "scale_factor":upsample_factor}
            else:
                self.upsample_kwargs = {"mode":upsample_mode, "size":upsample_size}
            self.upsample_layer = nn.Upsample(**self.upsample_kwargs)

    def output_dim(self, input_dim):
        """
        Calculate the output dimensions based on the input dimensions by applying the DeconvolutionBlock.

        Parameters:
            input_dim (tuple): The input dimensions of the tensor.

        Returns:
            tuple: The output dimensions after applying deconvolution and upsampling (if applicable).
        """
        spatial = tuple(input_dim[1:])
        #output_dim = (self.out_channels,*get_output_dim(input_dim[1:], **self.deconv_kwargs))
        if hasattr(self, "upsample_layer"):
            if self.upsample_scaling:
                spatial = tuple(int(x * f) for x, f in zip(spatial, self.upsample_kwargs["scale_factor"]))
            else:
                spatial = tuple(self.upsample_kwargs["size"])
        spatial = get_transposed_output_dim(spatial, **self.deconv_kwargs)
        return (self.out_channels, *spatial)

    def forward(self, x):
        """
        Forward pass through the ConvolutionBlock.

        Parameters:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after passing through the convolution, activation, batch normalization (if applicable), dropout (if applicable), and pooling (if applicable) layers.
        """
        if hasattr(self, "upsample_layer"):
            x = self.upsample_layer(x)
        x = self.deconvolution_layer(x)
        if hasattr(self, "batchnorm_layer"):
            x = self.batchnorm_layer(x)
        x = self.activation_layer(x)
        if hasattr(self, "dropout_layer"):
            x = self.dropout_layer(x)
        return x

###############################################################################
### Dense Block:
###############################################################################

class DenseBlock(nn.Module):
    def __init__(self, in_channels, out_channels, activation="identity",
                 use_batchnorm=True, use_dropout=False, dropout_prob=0.2):
        """
        Initializes a DenseBlock object.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            activation (str, optional): Type of activation function to use. Defaults to 'relu'.
            use_batchnorm (bool, optional): Whether to use batch normalization. Defaults to True.
            use_dropout (bool, optional): Whether to use dropout. Defaults to True.
            dropout_prob (float, optional): Probability of dropping out units. Defaults to 0.2.
        """
        super(DenseBlock, self).__init__()
        ### activation:
        self.activation_layer = get_activation_layer(activation)
        ### fully connected linear layer:
        self.linear_layer = nn.Linear(in_channels, out_channels, bias=True)
        ### batch normalization layer:
        if use_batchnorm:
            self.batchnorm_layer = nn.BatchNorm1d(out_channels)
        ### dropout layer:
        if use_dropout:
            self.dropout_layer = nn.Dropout(p=dropout_prob)

    def forward(self, x):
        """
        Performs the forward pass through the DenseBlock.

        Parameters:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after passing through the linear layer, batch normalization (if applicable), activation, and dropout (if applicable) layers.
        """
        x = self.linear_layer(x)
        if hasattr(self, "batchnorm_layer"):
            x = self.batchnorm_layer(x)
        x = self.activation_layer(x)
        if hasattr(self, "dropout_layer"):
            x = self.dropout_layer(x)
        return x

###############################################################################
### Latent Block:
###############################################################################

class NormalDistribution:
    def __init__(self, eps=1e-8):
        self.eps = eps

    def sample(self, mu, sigma):
        return mu + sigma * torch.randn_like(mu)

    def kldiv(self, mu, sigma):
        return 0.5 * (mu.square() + sigma.square() - 2 * torch.log(sigma + self.eps) - 1)


class LatentBlock(nn.Module):
    def __init__(self, in_channels, latent_dim):
        """
        Initialize the LatentBlock with specified parameters, setting up the linear layers for mu and sigma,
        activation functions, and the distribution for sampling.

        Args:
            in_channels (int): Number of input channels.
            latent_dim (int): Dimension of the latent space.
            distribution (str, optional): The type of distribution to use. Defaults to "normal".
        """
        super(LatentBlock, self).__init__()
        self.latent_dim = latent_dim
        ### linear layer for mu and sigma:
        self.mu_layer = nn.Linear(in_channels, self.latent_dim, bias=True)
        self.sigma_layer = nn.Linear(in_channels, self.latent_dim, bias=True)
        ### settings for distribution:
        self.mu_activation = get_activation_layer("identity")
        self.sigma_activation = get_activation_layer("softplus")
        self.distribution = NormalDistribution()

    def forward(self, x):
        """
        Forward pass through the LatentBlock.

        Parameters:
            x (torch.Tensor): Input tensor.

        Returns:
            z (torch.Tensor): Sampled latent variable.
            z_mu (torch.Tensor): Mean of latent variable.
            z_sigma (torch.Tensor): Standard deviation of latent variable.
            kldiv (torch.Tensor): Kullback-Leibler divergence between the distribution and the standard normal distribution.
        """
        mu = self.mu_activation(self.mu_layer(x))
        sigma = self.sigma_activation(self.sigma_layer(x))
        z = self.distribution.sample(mu,sigma)
        kldiv = self.distribution.kldiv(mu,sigma)
        return z,mu,sigma,kldiv

##############################################################################################################################################################
##############################################################################################################################################################
#
## NETWORKS (COMBINED BLOCKS): Encoder, Decoder and VariationalAutoencoder
#
##############################################################################################################################################################
##############################################################################################################################################################

#############################################################################################################################################################
#
## ENCODER:
#
##############################################################################################################################################################

class Encoder(nn.Module):
    def __init__(self,input_dim, latent_dim, conv_layers, dense_layers, conv_kwargs=None, dense_kwargs=None):
        """
        Initialize the Encoder with input dimensions, latent dimensions, CNN channels (conv_layers), and FCN channels (dense_layers).

        Parameters:
            input_dim (tuple): The dimensions of the input tensor.
            latent_dim (int): The dimension of the latent space.
            conv_layers (list): A list of integers representing the number of channels in the convolutional layers.
            dense_layers (list): A list of integers representing the number of channels in the dense layers.
            latent_kwargs (dict, optional): A dictionary with keyword arguments for the latent layer (e.g., setting distributions). Defaults to None.
            conv_kwargs (list, optional): A list of dictionaries with keyword arguments for the convolutional blocks. Defaults to None.
            dense_kwargs (list, optional): A list of dictionaries with keyword arguments for the dense blocks. Defaults to None.
        """
        super(Encoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        ### convolutional blocks:
        tensor_dim = input_dim
        if conv_kwargs is None:
            conv_kwargs = [{}]*len(conv_layers)
        self.conv_blocks = nn.ModuleList()
        for i in range(len(conv_layers)):
            convolution_block = ConvolutionBlock(tensor_dim[0],conv_layers[i],**conv_kwargs[i])
            self.conv_blocks.append(convolution_block)
            ### update tensor dimension:
            tensor_dim = convolution_block.output_dim(tensor_dim)

        ### flatten:
        self.intermediate_dim = tensor_dim
        tensor_dim = tensor_dim[0]*tensor_dim[1]*tensor_dim[2]

        ### fully connected blocks:
        if dense_kwargs is None:
           dense_kwargs = [{}]*len(dense_layers)
        self.dense_blocks = nn.ModuleList()
        for i in range(len(dense_layers)):
            self.dense_blocks.append(DenseBlock(tensor_dim,dense_layers[i],**dense_kwargs[i]))
            ### update tensor dimension:
            tensor_dim = dense_layers[i]

        ### latent block:
        self.latent_blocks = nn.ModuleList()
        self.latent_blocks.append(LatentBlock(tensor_dim,self.latent_dim))

    def forward(self,x):
        """
        Perform the forward pass through the Encoder.

        Parameters:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after passing through the convolutional and fully connected blocks, and the latent layer.
        """
        for block in self.conv_blocks:
            x = block(x)
        x = torch.flatten(x,1)
        for block in self.dense_blocks:
            x = block(x)
        latent_tensors = [block(x) for block in self.latent_blocks]
        return [torch.cat([tensor[i] for tensor in latent_tensors],dim=1) for i in range(4)]

##############################################################################################################################################################
#
## DECODER:
#
##############################################################################################################################################################

class Decoder(nn.Module):
    def __init__(self, latent_dim, intermediate_dim, dense_layers, deconv_layers, invlatent_kwargs=None, dense_kwargs=None, deconv_kwargs=None):
        """
        Initialize the Decoder with latent dimension, intermediate dimension, fully connected channels (dense_layers), and deconvolutional channels (deconv_layers).

        Parameters:
            latent_dim (int): The dimension of the latent space.
            intermediate_dim (tuple): The dimensions of the intermediate output of the Encoder.
            dense_layers (list): A list of integers representing the number of channels in the fully connected layers.
            deconv_layers (list): A list of integers representing the number of channels in the deconvolutional layers.
            invlatent_kwargs (dict, optional): A dictionary with keyword arguments for the inverse latent layer (e.g., activation function). Defaults to None.
            dense_kwargs (list, optional): A list of dictionaries with keyword arguments for the fully connected blocks. Defaults to None.
            deconv_kwargs (list, optional): A list of dictionaries with keyword arguments for the deconvolutional blocks. Defaults to None.

        Returns:
            None
        """
        super(Decoder, self).__init__()
        self.latent_dim = latent_dim
        self.intermediate_dim = intermediate_dim
        self.dense_layers = dense_layers.copy()

        ### inverse latent layer:
        invlatent_kwargs = invlatent_kwargs or {}
        self.dense_layers.append(intermediate_dim[0]*intermediate_dim[1]*intermediate_dim[2])
        self.inverse_latent_layer = DenseBlock(self.latent_dim, self.dense_layers[0], **invlatent_kwargs)

        ### dense blocks:
        if dense_kwargs is None:
            dense_kwargs = [{}]*len(self.dense_layers)
        self.dense_blocks = nn.ModuleList()
        for i in range(len(self.dense_layers)-1):
            self.dense_blocks.append(DenseBlock(self.dense_layers[i],self.dense_layers[i+1],**dense_kwargs[i]))

        ### unflatten:
        tensor_dim = self.intermediate_dim

        ### deconvolutional blocks:
        if deconv_kwargs is None:
            deconv_kwargs = [{}]*len(deconv_layers)
        self.deconv_blocks = nn.ModuleList()

        for i in range(len(deconv_layers)):
            deconvolution_block = DeconvolutionBlock(tensor_dim[0],deconv_layers[i],**deconv_kwargs[i])
            self.deconv_blocks.append(deconvolution_block)
            ### update tensor dimension:
            tensor_dim = deconvolution_block.output_dim(tensor_dim)
        self.output_dim = tensor_dim

    def forward(self, x):
        """
        Perform the forward pass through the Decoder.

        Parameters:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after passing through the fully connected and convolutional blocks.
        """
        x = self.inverse_latent_layer(x)
        for block in self.dense_blocks:
            x = block(x)
        x = torch.unflatten(x,1,self.intermediate_dim)
        for block in self.deconv_blocks:
            x = block(x)
        return x

##############################################################################################################################################################
#
## VARIATIONAL AUTOENCODER:
#
##############################################################################################################################################################

class VariationalAutoencoder(nn.Module):
    def __init__(self, encoder, decoder):

        super(VariationalAutoencoder, self).__init__()
        ### encoder & decoder:
        self.encoder = encoder
        self.decoder = decoder
        ### dimensions:
        self.input_dim = encoder.input_dim
        self.latent_dim = encoder.latent_dim

    def forward(self, x):
        """
        Forward pass through the VariationalAutoEncoder.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing the reconstructed input tensor, the mean of the latent variables, and the standard deviation of the latent variables.
        """
        z,mu,sigma,kldiv = self.encoder(x)
        x = self.decoder(z)
        return x,mu,sigma,kldiv

    @torch.no_grad()
    def encode(self,x):
        self.eval()
        return self.encoder(x.unsqueeze(0))

    @torch.no_grad()
    def decode(self,z):
        self.eval()
        return self.decoder(z)[0]

    @torch.no_grad()
    def autoencode(self,x):
        self.eval()
        z = self.encode(x)[0]
        return self.decode(z)

##############################################################################################################################################################
##############################################################################################################################################################
