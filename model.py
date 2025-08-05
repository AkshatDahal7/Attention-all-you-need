import torch
import torch.nn as nn
import math

class InputEmbeddings(nn.Module):
    #d_model => dimension of the vector which for this transformer is 512
    # vocab size needed so that each of the word gets it own 512 size table 

    def __init__(self, d_model : int, vocab_size : int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
      # nn.Embedding handles the batch size automatically so we don't need to specify it
        self.embedding = nn.Embedding(vocab_size, d_model)
    # why sqrt ? => To scale the embedding preventing it too small comparing -
    # -it to positional embedding

    # here x contains token ids of the given input
    def forward(self,x):
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):

    def __init__(self, d_model : int, seq_len : int, dropout : int):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        #create a matrix  pe == positional encoding
        pe = torch.zeros(seq_len, d_model)

        # creating a vecotr of seq_len with values from 0 to seq_len -1
        # unsqueeze so that all the element will hae its own row for easier calculation
        position = torch.arange(0, seq_len, dtype= torch.float).unsqueeze(1)

        # creating the denominator of formlau as given in the paper 
        # attention is all you need
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))

        # arange -> (start , end , step) these are parameters
        # apply sin to the even position 
        pe[:, 0::2 ] = torch.sin(position*div_term)

        # similar for odd position cosine 

        pe[:, 1::2] = torch.cos(position*div_term)

        pe = pe.unsqueeze(0)
        #need to save the tesor in the buffer 

        self.register_buffer("pe", pe)


    def forward(self,x):
        x = x + (self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)


class LayerNormalization(nn.Module):

    def __init__(self, eps : float = 10**-6)-> None:
        super().__init__()
        self.eps = eps
        #alpha and beta are learnable parameters
        self.alpha = nn.Parameter(torch.ones(1))  # multiply
        self.beta = nn.Parameter(torch.zeros(1)) # add


    def forward(self, x):
        #dim = -1 means the dimension of the last in x ie [batchsize ,seqlen, d_model]
        # dim = -1 here would find mean and std of the d_model
        mean = x.mean(dim = -1,keepdim = True)
        std = x.std(dim = -1,keepdim = True)
        #we apply the formula for layer normalization as given in the paper
        return self.alpha * (x - mean) / (std + self.eps) + self.beta
    

class feedForwardBlock(nn.Module):
    
    def __init__(self, d_model : int, d_ff : int, dropout : float )->None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff,d_model)

    def forward(self,x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))

 # This block allows the model to look at different parts of a sequence simultaneously and figure out
 #  which parts are most relevant to each other. It's like giving
 #  the model multiple "attention heads" that can focus on different types of relationships in the data
class multiHeadAttentionBlock(nn.Module):
    
    def __init__(self, d_model : int, h : int, dropout : float )->None:
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h==0, "d_model is not divisible by h"


        self.d_k = d_model/h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model,d_model)

        self.w_o = nn.Linear(d_model,d_model)
        self.dropout = nn.Dropout(dropout)


    @staticmethod
    def attention(query , key, value,mask, dropout : nn.Dropout):
        d_k = query.shape[-1]
        #@ -> gives matrix multiplication 
        # formaula is applied
        attention_scores = (query @ key.transpose(-2,-1))/math.sqrt(d_k)
        # mask is used to prevent the model from attending to the future time steps
        if mask is not None:
            attention_scores.masked_fill_(mask == 0 , -1e9)
        # any value less than -1e9 will be treated as 0 in softmax in next step
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        return(attention_scores@value) , attention_scores
# query, key and values are just copies of input which are  then matrix multiplied with the weights
    def forward(self, q, k ,v , mask):
            query = self.w_q(q)
            key = self.w_k(k)
            value = self.w_v(v)
# mask prevents attention to certain position like not letting it see the 
# words that comes after the current word
            query = query.view(query.shape[0], query.shape[1],self.h,self.d_k).transpose(1,2)
            key = key.view(key.shape[0], key.shape[1],self.h,self.d_k).transpose(1,2)
            value = value.view(value.shape[0], value.shape[1],self.h,self.d_k).transpose(1,2)

            x, attention_scores = multiHeadAttentionBlock.attention(query,key, value,mask, self.dropout)
        #(Batch, h , seqlen,d_k)-> (batch, seqlen, h ,dk)->after concat(batch,seqlen,d_model)
            x = x.transpose(1,2).contiguous().view(x.shape[0], -1 ,self.h*self.d_k)

            return self.w_o(x)
    
# to skip the layerrs as showing in figure 
class residualConnection(nn.Module):
    def __init__(self, dropout : float)-> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self,x , sublayer):
        return x + self.dropout(sublayer(self.norm(x)))
    
# the whole block of incoder excluding the embedding part
class encoderBlock(nn.Module):
    def __init__(self, self_attention_block : multiHeadAttentionBlock ,
                  feed_forward_block : feedForwardBlock, dropout : float)-> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList([residualConnection(dropout) for _ in range(2)])

    def forward(self,x,src_mask):
        x = self.residual_connection[0](x, lambda x:self.self_attention_block(x,x,x,src_mask))
        x = self.residual_connection[1](x,self.feed_forward_block)
        return x
    

class encoder(nn.Module):
    def __init__(self, layers : nn.ModuleList)-> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()


    def forward (self , x , mask):
        for layer in self.layers:
            x = layer(x,mask)
        return self.norm(x)
    

class decoderBlock(nn.Module):

    def __init__(self, self_attention_block : multiHeadAttentionBlock, cross_attention_block : multiHeadAttentionBlock
                 , feed_forward_block, dropout : float)->None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList([residualConnection(dropout) for _ in range(3)])

    def forward(self,x, encoder_output,src_mask,tgt_mask):
        x = self.residual_connection[0](x,lambda x : self.self_attention_block(x,x,x,tgt_mask))
        x = self.residual_connection[1](x,lambda x : self.cross_attention_block(x,encoder_output,encoder_output
                                                                                ,tgt_mask))
        
        x = self.residual_connection[2](x,self.feed_forward_block)
        return x
    
class decoder(nn.Module):

    def __init__(self, layers : nn.ModuleList)->None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self,x,encoder_output,src_mask,tgt_mask):
        for layer in self.layers:
            x = layer(x,encoder_output, src_mask , tgt_mask)
        return self.norm(x)
    

class projectionLayer(nn.Module):

    def __init__(self,d_model : int , vocab_size : int)->None:
        super.__init__()
        self.proj = nn.Linear(d_model,vocab_size)
    
    def forward(self,x):
        return torch.log_softmax(self.proj(x),dim=-1)
    

class Transformer(nn.Module):

    def __init__(self, encoder : encoder, decoder : decoder,src_embed : InputEmbeddings
                 , tgt_embed : InputEmbeddings, src_pos : PositionalEncoding ,tgt_pos :
                 PositionalEncoding, generator : projectionLayer)->None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = generator

    def encode(self,src,src_mask):
        scr = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(scr,src,src_mask)
    
    def decode(self,tgt,encoder_output,src_mask,tgt_mask):
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt,encoder_output,src_mask,tgt_mask)
    
    def project(self, x):
        return self.projection_layer(x)
    

class Transformer(nn.Module):

    def __init__(self, encoder: encoder, decoder: decoder, src_embed: InputEmbeddings, 
                 tgt_embed: InputEmbeddings, src_pos: PositionalEncoding, tgt_pos: PositionalEncoding,
                   projection_layer: projectionLayer) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        # (batch, seq_len, d_model)
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)
    
    def decode(self, encoder_output: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, tgt_mask: torch.Tensor):
        # (batch, seq_len, d_model)
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)
    
    def project(self, x):
        # (batch, seq_len, vocab_size)
        return self.projection_layer(x)
    
def build_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_len: int, tgt_seq_len: int, d_model: int=512, N: int=6, h: int=8, dropout: float=0.1, d_ff: int=2048) -> Transformer:
    # Create the embedding layers
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

    # Create the positional encoding layers
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)
    
    # Create the encoder blocks
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention_block = multiHeadAttentionBlock(d_model, h, dropout)
        feed_forward_block = feedForwardBlock(d_model, d_ff, dropout)
        encoder_block = encoderBlock(d_model, encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    # Create the decoder blocks
    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention_block = multiHeadAttentionBlock(d_model, h, dropout)
        decoder_cross_attention_block = multiHeadAttentionBlock(d_model, h, dropout)
        feed_forward_block = feedForwardBlock(d_model, d_ff, dropout)
        decoder_block = decoderBlock(d_model, decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)
    
    # Create the encoder and decoder
    encoder = encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = decoder(d_model, nn.ModuleList(decoder_blocks))
    
    # Create the projection layer
    projection_layer = projectionLayer(d_model, tgt_vocab_size)
    
    # Create the transformer
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)
    
    # Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return transformer
        