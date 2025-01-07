#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2025"
__credits__ = ("Ed Brooksbank, Morgan Hayward, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Daniel Thompson",
               "Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Luca Mureddu $"
__dateModified__ = "$dateModified: 2025-01-07 14:38:05 +0000 (Tue, January 07, 2025) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2020-08-7 09:30:25 +0000 (Fri, August 7, 2020) $"
#=========================================================================================
# Start of code
#=========================================================================================


import numpy as np
import abc
from typing import Tuple, List
from ccpn.util.Logging import getLogger


class _MatchingAbc(abc.ABC):

    name = 'Matching Abc'
    info = 'Abc class'

    @abc.abstractmethod
    def getMatchingPairIndices(self, references, targets, **kwargs) -> List[Tuple[int, int]]:
        '''
        :param references: iterable, (1D array, list, tuple) containing items to be matched to the targets
        :param targets: iterable, as references, but not necessarily with same length.
        :param kwargs: any required for the algorithm, Ideally none or predefined.
        :return: Matches as list of tuple, where references is at index 0, targets is at index 1
        references = [1.2, 2.5, 3.6]
        targets = [1.3, 2.6, 3.4]
        expected indicesPairs -> [(0, 0), (1, 1), (2, 2)]
        '''
        return [(int,int),]


    def getMatchingPair(self, references, targets, **kwargs):
        '''
        :param references: iterable, (1D array, list, tuple) containing items to be matched to the targets
        :param targets: iterable, as references, but not necessarily with same length.
        :param kwargs: any required for the algorithm, Ideally none or predefined.
        :return: Matches as list of tuple, where references is at index 0, targets is at index 1 of the internal tuples.

        references = [1.2, 2.5, 3.6]
        targets = [1.3, 2.6, 3.4]
        expected pairs -> [(1.2, 1,3), (2.5, 2.6), (3.6, 3.4)]
        '''
        return list((references[pair[0]], targets[pair[1]]) for pair in self.getMatchingPairIndices(references, targets, **kwargs))

    def getMatchingPeaksPair(self, references, targets, matchOnPeakProperty='ppmPositions', **kwargs):
        '''
        :param references: reference peaks (1D) in a list or array
        :param targets: target peaks (1D) in a list or array
        :param kwargs: any required for the algorithm,
        :return: Matches as list of tuple, where the first item in the tuple is the reference, the second is the matched target.
        '''
        rp = self._getValues4PeakProperty(references, matchOnPeakProperty)
        tp = self._getValues4PeakProperty(references, matchOnPeakProperty)
        return list((references[pair[0]], targets[pair[1]]) for pair in self.getMatchingPairIndices(rp, tp, **kwargs))

    def _getValues4PeakProperty(self, peaks, matchOnPeakProperty):
        values = []
        allowedAttrs = ['ppmPositions', 'pointPositions', 'position', 'annotation', 'serial']
        if matchOnPeakProperty not in allowedAttrs:
            raise RuntimeError(f'Matching on peak property not allowed. Please use one of {"".join(allowedAttrs)}')
        for _rp in peaks:
            vv = getattr(_rp, matchOnPeakProperty)
            if isinstance(vv, (list,tuple)) and len(vv)>0:
                values.append(vv[0]) #take only first dim
            if isinstance(vv, str):
                values.append(vv)
            if vv is None or '':
                getLogger().warning(f'Value None or empty string for peak {_rp.pid}. Property:{matchOnPeakProperty}.'
                                    f' Used Peak serial instead')
        return np.array(values)


class NearestMatch(_MatchingAbc):

    name = 'Nearest Match'
    info = 'Finds the nearest points of the target for each reference.'

    @staticmethod
    def _nearestMatchIndices(references, targets):
        return np.array((np.arange(len(references)), np.abs(references - np.array([targets]).T).argmin(axis=0))).T

    def getMatchingPairIndices(self, references, targets, **kwargs):
        return NearestMatch._nearestMatchIndices(references, targets)



class StringMatch(_MatchingAbc):

    name = 'Annotation Match'
    info = 'Match two arrays by an exact string match.'

    @staticmethod
    def matchByString(references, targets):
        """
        :param references: an array of str
        :param targets:  an array of str
        :return: indexes of the matches as list of list of two [[indx1, indx2],...]
        """
        matches = []
        for iref, reference in enumerate(references):
            for itar, target in enumerate(targets):
                if reference == target:
                    matches.append([iref, itar])
        return np.array(matches)

    def getMatchingPeaksPair(self, references, targets, **kwargs):
        '''
        :param references: reference peaks (1D) in a list or array
        :param targets: target peaks (1D) in a list or array
        :param kwargs: any required for the algorithm,
        :return: Matches as list of tuple, where the first item in the tuple is the reference, the second is the matched target.
        '''
        rp = np.array([p.annotation for p in references]).astype(str)
        tp = np.array([p.annotation for p in targets]).astype(str)
        return list((references[pair[0]], targets[pair[1]]) for pair in self.getMatchingPairIndices(rp, tp, **kwargs))

    def getMatchingPairIndices(self, references, targets, **kwargs):
        return StringMatch.matchByString(references, targets)


class PeakSerialMatch(_MatchingAbc):

    name = 'PeakSerial Match'
    info = 'Finds match by serial. This can be a strategy ONLY when copying peaks from on list to another, ' \
           'because the serial number will be preserved, they are effectively the same peak therefore a perfect match.'

    def getMatchingPeaksPair(self, references, targets, **kwargs):
        '''
        :param references: reference peaks (1D) in a list or array
        :param targets: target peaks (1D) in a list or array
        :param kwargs: any required for the algorithm,
        :return: Matches as list of tuple, where the first item in the tuple is the reference, the second is the matched target.
        '''
        rp = np.array([p.serial for p in references]).astype(int)
        tp = np.array([p.serial for p in targets]).astype(int)
        return list((references[pair[0]], targets[pair[1]]) for pair in self.getMatchingPairIndices(rp, tp, **kwargs))

    def getMatchingPairIndices(self, references, targets, **kwargs):
        """
        :param references: array of peak serial (int)
        :param targets: array of peak serial (int)
        :return: list of list. Pair of indices, where one serial is closest to a serial in the other array.
        It uses the nearestMatch, for simplicity, but it could be replaced it with a routine based on
        "argwhere" rather then "argmin".
        """
        return NearestMatch._nearestMatchIndices(references, targets)


class KmeansMatch(_MatchingAbc):

    name = 'Kmeans Match'
    info = 'Clusters observations using the Kmeans algorithm. '

    def getMatchingPairIndices(self, ref, tar, **kargs):
        return KmeansMatch._kmeansMatchIndices(ref, tar, **kargs)

    @staticmethod
    def _kmeansMatchIndices(references, targets, **kwargs):
        n_clusters = kwargs.get('n_clusters')
        if not n_clusters: # make as many clusters as targets length
            n_clusters = len(targets)
        points = KmeansMatch._prepareArrays([references, targets])
        pointsIndices = KmeansMatch._prepareArrays([np.arange(len(references)), np.arange(len(targets))])
        ykmeans = KmeansMatch._computeKMeans(points, n_clusters=n_clusters, max_iter=1000)
        clusters = KmeansMatch._getClusters(ykmeans, points)
        clusters_ind = KmeansMatch._getClusters(ykmeans, pointsIndices)
        ixs = []
        for cluster in clusters: # remap ref and targ indices from clusters values, as we lost the original indices by groupping all in a flat array.
            if len(cluster)>1:
                rIXs = []
                tIXs = []
                for clusterItem in cluster:
                    r = KmeansMatch._getValidV(np.where([references == clusterItem]))
                    t = KmeansMatch._getValidV(np.where([targets == clusterItem]))
                    if r:
                        rIXs.append(r)
                    if t:
                        tIXs.append(t)
                for ri in rIXs: #this step might indroduce errors when more then 2 items in the same cluster cause ambiguities, eg: (2 ref, 2 tar)
                    for ti in tIXs:
                        ixs.append((ri, ti))
        return KmeansMatch._removeDuplicates(ixs)

    @staticmethod
    def _computeKMeans(points, **kwargs):
        from sklearn.cluster import KMeans
        kmeans = KMeans(**kwargs)
        kmeans.fit(points)
        fitPrediction = kmeans.fit_predict(points)
        return fitPrediction

    @staticmethod
    def _prepareArrays(data):
        '''
        :param data: list of 1D arrays, to be concatenated
        :return: a 2D array, original arrays merged in one flat array, stacked with a ones array.
        '''
        points = np.concatenate(data)
        points1 = np.ones(points.shape)
        return np.stack([points, points1], axis=1)

    @staticmethod
    def _getClusters(fittedData, originalData):
        '''
        :param fittedData:  array after computing Kmeans
        :param originalData: the original nd array used as input for the fitting
        :return: a list of arrays containing the  predicted clusters
        '''
        clusters = []
        for i, j in enumerate(fittedData):
            cluster = originalData[fittedData == i, 0]
            if len(cluster) > 0:
                clusters.append(cluster)
        return clusters

    @staticmethod
    def _getValidV(r):

        if len(r) > 1:
            r = r[1]
            if len(r) > 0:
                r = r[0]
        return r

    @staticmethod
    def _removeDuplicates(ll):
        return [t for t in (set(tuple(i) for i in ll))]




class DTWMatch(_MatchingAbc):

    name = 'DTW Match'
    info = 'Matches each reference to the target observations using a Dynamic Time Warping algorithm. \n' \
           'Best results when the two vectors are similar in length. \n' \
           'Not recommended for 1H experiment when the ' \
           'matching target has a reduced number of observations due to broadening events.'

    def getMatchingPairIndices(self, references, targets, **kwargs):
        return DTWMatch._dtwMatchIndices(references, targets)

    @staticmethod
    def _dtwMatchIndices(references, targets):
        '''
        Dynamic Time Warping, re-implementation as seen in 
        https://towardsdatascience.com/dynamic-time-warping-3933f25fcdd
        '''
        n, m = len(references), len(targets)
        matrix = np.zeros((n + 1, m + 1))
        for i in range(n + 1):
            for j in range(m + 1):
                matrix[i, j] = np.inf
        matrix[0, 0] = 0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(references[i - 1] - targets[j - 1])
                aMin = np.min([matrix[i - 1, j], matrix[i, j - 1], matrix[i - 1, j - 1]])
                matrix[i, j] = cost + aMin
        i, j = np.array(matrix.shape) - 2
        matchesIndices = [(i, j)]
        while not (i == j == 0):
            tb = np.argmin((matrix[i, j], matrix[i, j + 1], matrix[i + 1, j]))
            if tb == 0: i -= 1; j -= 1
            elif tb == 1: i -= 1
            else: j -= 1
            matchesIndices.append((i, j))
        matchesIndices.reverse()
        return matchesIndices
    
    

class MatAlignMatch(_MatchingAbc):

    name = 'MatAlign Match'
    info = ''

    def getMatchingPairIndices(self, references, targets, **kwargs):
        from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatAlign import matchedPairsIndices
        return matchedPairsIndices(references, targets, **kwargs)


MatchingAlgorithms = [
StringMatch,
                NearestMatch,
                      KmeansMatch,
                      DTWMatch, ]
MatchingAlgorithmsNames = [x.name for x in MatchingAlgorithms]
MatchingAlgorithmsDict = {x.name:x for x in MatchingAlgorithms}

def match1Dpeaks(referencePeaks, targetPeaks, engine=NearestMatch, **kwargs):
    '''
    :param referencePeaks: obj list of 1D peaks
    :param targetPeaks: obj list of 1D peaks
    :param engine: one of the available MatchingAlgorithms. (not instantiated)
    :param kwargs: any required for the matching algorithm. See individual documentations.
    :return: list of tuples of two items. Item 0 always the reference peak, item 1 always the target peak.
    tuples cannot be of any different length.
    '''
    if engine not in MatchingAlgorithms: raise ValueError('Engine not recognised.')
    mm = engine()
    matchedPairs = mm.getMatchingPeaksPair(referencePeaks, targetPeaks, **kwargs)
    return matchedPairs


################################################################
########################### testing ############################
################################################################
#  see testingMatchAlgorithms.py file for testing examples



