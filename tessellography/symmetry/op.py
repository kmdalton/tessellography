import numpy as np

class Op(object):
    def __init__(self, op):
        """
        op : str
        """
        self.R,self.t = Op.string2arrays(op)

    @staticmethod
    def string2arrays(op):
        x,y = op.split(',')
        R = [
            [
        return

if __name__=="__main__":
    op_str = "y-x+0.5,2/3 x + y"
    op = op(op_str)
