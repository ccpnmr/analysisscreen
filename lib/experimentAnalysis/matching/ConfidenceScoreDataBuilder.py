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
import pandas as pd
import abc
import itertools
from collections import defaultdict
from ccpn.core.lib.PeakPickers.PeakSnapping1D import _SnapFlag, _countNearUnpickedMaxima
from ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisLib import _findClosestShifts
from collections import OrderedDict as od
from ccpn.core.lib.PeakPickers.PeakSnapping1D import _1DregionsFromLimits
from ccpn.core.lib.PeakPickers.PeakPicker1D import _find1DMaxima, _find1DPositiveMaxima
from ccpn.core.Peak import Peak
from ccpn.util.Logging import getLogger
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
from ccpn.core.lib.SpectrumLib import _1DRawDataDict


OTHERLIMIT = 1 # tolerance for a searching region of overlap in ppm limit for unkwnow isotopeCodes
OtherICValue = 'OtherICValue'
MeanDeltaPositions = 'MeanDeltaPositions'
IntraOverlaps = 'IntraOverlaps'
InterOverlaps = 'InterOverlaps'
unpickedPeaks = 'UnpickedPeaks'
SignalToNoiseThreshold = 'SignalToNoiseThreshold'
Label = 'label'
ID = 'ID'

class MatchingPeaksError(object):

    def __init__(self, peaks, intraLimits=None, unpickedLimits=0.1,
                 rawDataDict=None):

        self.peaks = [p for p in peaks if isinstance(p, Peak) and p is not None]
        self.intraLimits = intraLimits
        self.unpickedLimits = unpickedLimits # a ppm limit to search left and right to the peak for unpicked maxima above noise levels
        self._limitsByIsotopeCode = { # used if  intraLimits are not given
                                                    '1H'    : 0.02,
                                                    '19F'   : 0.02,
                                                    '13C'   : 0.5,
                                                    '15N'   : 0.2,
                                                    OtherICValue:OTHERLIMIT,
                                                    }

        self._combinations = list(itertools.combinations(self.peaks, 2))
        self._1DRawDataDict =  rawDataDict or _1DRawDataDict()

    def _buildDataFromProject(self):
        """
        build a table with all peaks
        spectrumPid, peakListPid, peakPid, pos, height, peakSNR, peakFoM,
        """
        return

    @staticmethod
    def _makeConditionForID(df, theId, inf=1e20):
        dff = df[df[ID] == theId]
        columns = [MeanDeltaPositions, IntraOverlaps, InterOverlaps, unpickedPeaks, SignalToNoiseThreshold]
        condDf = dff[columns]
        conds = []
        for i, row in condDf.iterrows():
            condX = []
            for header, values in row.items():
                values = values.replace('x', header)
                values = values.replace('inf', str(inf))
                condX.append(values)
            cond = ' & '.join(condX)
            conds.append(cond)
        return conds

    def setLimitsByIsotopeCode(self, limits:dict):
        self._limitsByIsotopeCode.update(limits)

    def _getLimitsByAxisCodes(self, spectrum):
        """ Given a peak, get the spectrum axisCodes,
            map the spectrum IsotopeCode to the internal
            tolerance limits
        """
        limits = []
        isotopeCodes = spectrum.getByAxisCodes('isotopeCodes', spectrum.axisCodes)
        for isotopeCode in isotopeCodes:
            value = self._limitsByIsotopeCode.get(isotopeCode)
            if value is None:
                value = self._limitsByIsotopeCode.get(OtherICValue, OTHERLIMIT)
            limits.append(value)
        return limits

    @staticmethod
    def _getNonZero(value):
        if value == 0:
            return np.nextafter(0, 1)
        return value

    def _getDeltaMatchedPeaks(self, peakA, peakB):
        matchingArray = np.array(peakA.position)
        matchedArray = np.array(peakB.position)
        return abs(matchingArray-matchedArray)

    @staticmethod
    def _getPeaksCountWithLimits(origPeak, destPeak, searchingRegion,  figureOfMeritThreshold=1):
        origSpectrum = origPeak.spectrum
        if origSpectrum.dimensionCount >1:
            _all = np.array([np.array(p.getByAxisCodes('position', origSpectrum.axisCodes)) for p in origPeak.peakList.peaks if p != origPeak if p.figureOfMerit >=figureOfMeritThreshold])
            pos = np.array(destPeak.getByAxisCodes('position', destPeak.spectrum.axisCodes))
        else: # getByAxisCodes is very time-expensive and not necessary for 1D!
            _all = np.array([np.array(p.position) for p in origPeak.peakList.peaks if p != origPeak  if p.figureOfMerit >=figureOfMeritThreshold])
            pos = np.array(destPeak.position)

        if len(_all) == 0:
            return 0
        try:
            deltas = np.abs(_all) - np.abs(pos)
            withinLimitsBools = np.all(np.abs(deltas) <= np.array(searchingRegion), axis=1)
        except Exception as err:
            withinLimitsBools = []
            getLogger().warning(f'Error in counting peaks within limits {err}. {origPeak, destPeak, searchingRegion,  pos}')
        return np.sum(withinLimitsBools)

    def _getOtherMaxima(self, peakA, peakB, onlyHigher=True):
        """Get unpicked maxima in the peakA.spectrum
         using as limits peakA and peakB positions.
         # to be consider as new maxima peaks need to:
            - be higher intensity than  peakA, peakB (optional arg, default True)
            - be at different position (+/- limits) than  peakA, peakB
            - between  peakA and  peakB positions

         Only 1D for now """

        sp = peakA.spectrum
        proximityTollerance = 1.e-3
        if not self._areCompatibleSpectra(sp, peakB.spectrum):
            getLogger().warning('Spectra not compatible (AxisCodes mismatch)')
            return []
        if not sp.dimensionCount + peakB.spectrum.dimensionCount == 2:
            getLogger().warning('This routine is available only for 1D spectra')
            return []

        if not self._1DRawDataDict or not sp in self._1DRawDataDict:
            getLogger().warning(f'Raw data for {sp.pid}  not found')
            return []
        x,y = self._1DRawDataDict.get(sp, ([],[]))
        xRf, yRf = _1DregionsFromLimits(x,y, [peakA.position[0], peakB.position[0]])
        positiveThreshold = float(np.median(y) + 1 * np.std(y)) * 2
        maxVR, minVR = _find1DPositiveMaxima(yRf, xRf, positiveThreshold)
        knownPositions =  [
                                        peakA.position[0],
                                        peakB.position[0]
                                        ]
        # filter known
        allFound = maxVR + minVR
        for maximum in allFound:
            pos, intens = maximum
            if any(np.isclose(pos, knownPositions, proximityTollerance)): #it's so close that can be considered the same peak
                allFound.remove(maximum)

        condidates = []
        for i in allFound:
            pos, height = i
            if onlyHigher:
                if abs(height)>peakA.height or abs(height)>peakB.height:
                    condidates.append(i)
            else:
                condidates.append(i)

        return condidates

    def _areCompatibleSpectra(self, sp1, sp2):
        return sp1.axisCodes == sp2.axisCodes

    def getAllPeaks(self):
        """All peaks in  the peaklists of peaks"""
        return np.sum([len(p.peakList.peaks) for p in self.peaks])

    def getUnpickedCount(self):
        seen = []
        inverseCombinations = [(b, a) for a, b in self._combinations]
        combinations = self._combinations + inverseCombinations
        for combo in  combinations:
            seen.extend(self._getOtherMaxima(*combo, onlyHigher=False))
        return float(len(set(seen)))

    def getIntraOverlaps(self ,  figureOfMeritThreshold=1):
        # intra-overlaps count. Peaks within a distance in the same peaklist
        # Ordered as overlapped in matchingPeak, matchedPeak, others peaklists
        # TODO expand  peaks if the matchingPeak.referenceSpectra is part of  a mixture
        intraOverlaps = []
        for p in self.peaks:
            intraLimits = self.intraLimits
            if intraLimits is None:
                intraLimits = self._getLimitsByAxisCodes(p.spectrum)
            _c = self._getPeaksCountWithLimits(p, p, intraLimits,  figureOfMeritThreshold= figureOfMeritThreshold)
            intraOverlaps.append(_c)
        return np.sum(intraOverlaps)

    def getInterOverlaps(self, figureOfMeritThreshold=1):
        totalOverlpapped = []
        for combo in self._combinations:
            origPeak, destPeak = combo
            posA = abs(origPeak.position[0])
            posB = abs(destPeak.position[0])
            limits = [posA, posB]
            smaller, larger = min(limits), max(limits)

            x1 = np.array([np.array(p.position[0]) for p in origPeak.peakList.peaks if p != origPeak  if p.figureOfMerit >=figureOfMeritThreshold])
            x2 = np.array( [np.array(p.position[0]) for p in destPeak.peakList.peaks if p != destPeak if p.figureOfMerit >= figureOfMeritThreshold])
            x1 = np.abs(x1)
            x2 = np.abs(x2)
            x = np.concatenate([x1, x2])
            x = np.unique(x)
            withinLimitsBools = np.where((x < larger) & (x > smaller))
            count = x[withinLimitsBools]
            count  = len(count)
            totalOverlpapped.append(count)
        return np.sum(totalOverlpapped)

    def getPeakDeltas(self):
        deltas = []
        for combo in self._combinations:
            deltaMatchedPeaks = np.nanmean(self._getDeltaMatchedPeaks(*combo))
            deltas.append(deltaMatchedPeaks)
        return deltas

    @staticmethod
    def calculateError(deltas, intra, inter, unpicked, overlapFactor=3):
        totalOverlapsCount = np.sum([intra,
                                     inter*overlapFactor,
                                     unpicked*overlapFactor])
        delta = abs(np.nanmean(deltas))
        delta = MatchingPeaksError._getNonZero(delta)
        return delta * totalOverlapsCount

    def calculateErrorScore(self):

        e = self.calculateError(
                                deltas= self.getPeakDeltas(),
                                intra=self.getIntraOverlaps(),
                                inter=self.getInterOverlaps(),
                                unpicked= self.getUnpickedCount(),
                                )
        return e


def _calculateMatchingScoresFromConditionData(project, matchingData, conditionData, intraLimits=[0.005], rawDataDict=None, rowIds=None):
    ids = []
    if not rawDataDict:
        rawDataDict = _1DRawDataDict()

    condDict = defaultdict(list)
    conditionData.set_index(ID, inplace=True, drop=False)
    for ix, row in conditionData.iterrows():
        conds = MatchingPeaksError._makeConditionForID(conditionData, ix, inf=1e20)
        condDict[ix].append(conds)

    for ix, row in matchingData.iterrows():
        if row[mv.Reference_Flag_Label] == mv.EXCLUDED:
            ids.append(None)
            continue
        # if rowIds is not None:
        #     for rowId in rowIds:
        #         # TODO filter only to a specific row instead of recalculating all
        #         pass



        pidHeaders = [mv.Reference_PeakPid, mv.Control_PeakPid, mv.Target_PeakPid, mv.Displacer_PeakPid]
        pids = [row[header] for header in pidHeaders]
        peaks = project.getByPids(pids)

        mp = MatchingPeaksError(peaks, intraLimits=intraLimits,  rawDataDict=rawDataDict)
        deltas = mp.getPeakDeltas()
        meanDeltas = np.nanmean(deltas)
        intra = mp.getIntraOverlaps()
        inter = mp.getInterOverlaps()
        unpicked = mp.getUnpickedCount()
        controlSNratio = row[mv.Control_PeakSNR]
        txt = f'Deltas: {meanDeltas} -- intra: {intra} -- inter: {inter} -- unpicked: {unpicked} -- lowSNratio: {controlSNratio}'

        resultBools = defaultdict(list)
        for _id, conds in condDict.items():
            for cond in conds[-1]:
                cond = cond.replace(MeanDeltaPositions, str(meanDeltas))
                cond = cond.replace(IntraOverlaps, str(intra))
                cond = cond.replace(InterOverlaps, str(inter))
                cond = cond.replace(unpickedPeaks, str(unpicked))
                cond = cond.replace(SignalToNoiseThreshold, str(controlSNratio))
                try:
                    result = eval(cond)
                    # print('cond => ',_id, result, ' ==> ', cond)
                    resultBools[_id].append(result)
                except Exception as err:
                    getLogger().warning(f'Error calculating matching Score. {err}. Failed ID: {_id}, Condition:  {cond}')
        condsMet = []
        for ii, bools in resultBools.items():
            if any(bools):
                condsMet.append(ii)

        flags = [pk._snapFlag for pk in peaks if pk._snapFlag]
        negFlags = any([fl <0 for fl in flags])

        if len(condsMet)>0:
            bestId = np.max(condsMet)
            if negFlags and bestId >=0:
                bestId -= 1 # this because there are unsnapped peaks

            ids.append(bestId)
        else:
            bestId = -1
            if negFlags:
                ids.append(bestId)
            else:
                ids.append(None)

        # print(f'SCORE --> {ix} == {bestId} -- negFlags:{negFlags} ==== {txt}')
    matchingData[mv.Reference_PeakMatchScore] = ids
    return matchingData


#############################
## _original Classifier, not currently used.
#############################

class ClassifierFeatures(abc.ABC):

    _dataFrame = pd.DataFrame()

    @property
    def labels(self) -> list:
        # your labels in a list of words.
        labels = [str, ...]
        return labels

    @property
    def dataFrame(self):
        # define the dataFrame structure...
        return self._dataFrame

    @dataFrame.setter
    def dataFrame(self, dataFrame):
        self._dataFrame = dataFrame

    @abc.abstractmethod
    def updateDataFrame(self, *args):
        df = self.dataFrame
        # do operation on the df...
        self.dataFrame = df

    @abc.abstractmethod
    def getLabelsDict(self, *args) -> od:
        dd = od()
        for i, label in enumerate(self.labels):
            dd[i] = label
        return dd

    def invertedLabDict(self):
        dd = self.getLabelsDict()
        return dd.__class__(map(reversed, dd.items()))

class ScreenMatchFeatures(ClassifierFeatures):

    ABS_Delta_Reference_TargetPeak_Header = 'ABS_Delta_Reference_TargetPeak'
    # ABS_Delta_Control_TargetPeak_Header = 'ABS_Delta_Control_TargetPeak'
    ReferencePeaks_withinLimit_Header = 'ReferencePeaks_withinLimit'
    TargetPeaks_withinLimit_Header = 'TargetPeaks_withinLimit'
    otherCloserRefPeaksToTargetHeader = 'CloserReferencesPeaks_matched_to_targetPeak'
    ReferencePeak_SNR_Header = 'ReferencePeak_SNR'
    # ControlPeak_SNR_Header = 'ControlPeak_SNR'
    TargetPeak_SNR_Header = 'TargetPeak_SNR'
    Label_value_Header = 'Label_value'
    Label_ID_Header = 'Label_ID'
    UNLIKELY = 'unlikely'
    VERY_LOW = 'very_low'
    LOW = 'low'
    MEDIUM = 'medium'
    HIGH = 'high'
    VERY_HIGH = 'very_high'

    _features =  [
                         ABS_Delta_Reference_TargetPeak_Header,
                         otherCloserRefPeaksToTargetHeader,
                         ReferencePeaks_withinLimit_Header,
                         TargetPeaks_withinLimit_Header,
                         ReferencePeak_SNR_Header,
                         TargetPeak_SNR_Header,
                        ]
    columns = _features + [ Label_ID_Header]
    _dataFrame = pd.DataFrame(columns = columns)
    @property
    def labels(self):
        matchingLabels = [
                            ScreenMatchFeatures.UNLIKELY,  # 0
                            ScreenMatchFeatures.VERY_LOW,  # 1
                            ScreenMatchFeatures.LOW,       # 2
                            ScreenMatchFeatures.MEDIUM,    # 3
                            ScreenMatchFeatures.HIGH,      # 4
                            ScreenMatchFeatures.VERY_HIGH  # 5
                         ]
        return matchingLabels

    def updateDataFrame(self, referencePeak, targetPeak, referenceOverlapsTolerance = 0.001,
                        targetOverlapsTolerance = 0.005,
                        label_ID = None):
        df = self.dataFrame
        _row = self.getFeaturesData(referencePeak, targetPeak, referenceOverlapsTolerance, targetOverlapsTolerance)
        df = df.append(_row, ignore_index=True)
        self.dataFrame = df
        return df

    def getLabelsDict(self):
        return super().getLabelsDict()

    @staticmethod
    def _getFeaturesData(referencePeak, targetPeak,
                         sampleReferenceSingletons,
                        referenceOverlapsTolerance = 0.001,
                        targetOverlapsTolerance = 0.005,
                        label_ID = None,
                         ):
        '''
        :param referencePeak:
        :param targetPeak:
        :param referenceOverlapsTolerance: consider two peaks overlapped if below this threshold
        :param targetOverlapsTolerance:  consider a match dubious if a target peak has a neighbour peak within this threshold.
        :param label_ID: int 0-5 as the matching label index (0 = Unlikely, 5 = VeryHigh). None Default.
                        This will be set manually eg in the GUI module MatchesTraining.
        :return: dataFrame
        '''
        targetSpectrum = targetPeak.peakList.spectrum
        references = sampleReferenceSingletons.get(targetSpectrum.sample.pid, [])
        referencesPeaks = [p for reference in references for p in reference.peakLists[-1].peaks] # all peaks in all references for the mixture # could be cached
        referencesPeakPositions = np.array([p.position[0] for p in referencesPeaks])
        targetPeaks = targetPeak.peakList.peaks
        targetPeakPositions = np.array([p.position[0] for p in targetPeaks])
        #calculations
        absDeltaReferenceTargetPeak = abs(referencePeak.position[0] - targetPeak.position[0])
        referencePeaksWithinLimit = _findClosestShifts(referencesPeakPositions, referencePeak.position[0], absDeltaReferenceTargetPeak+referenceOverlapsTolerance)
        referencePeaksWithinLimitOtherSide = _findClosestShifts(referencesPeakPositions, referencePeak.position[0],
                                                       -absDeltaReferenceTargetPeak-referenceOverlapsTolerance)
        referencePeaksWithinLimit = np.concatenate([referencePeaksWithinLimit, referencePeaksWithinLimitOtherSide])
        otherCloserRefPeaksToTarget = np.sum(referencePeaksWithinLimit<absDeltaReferenceTargetPeak)-1
        referencePeaksWithinLimitCount = len(referencePeaksWithinLimit)-1
        targetPeaksWithinLimitCount= len(_findClosestShifts(targetPeakPositions, targetPeak.position[0], targetOverlapsTolerance)) - 1
        referencePeak_SNR = referencePeak.signalToNoiseRatio
        # targetPeak_SNR = targetPeak.signalToNoiseRatio # do not use target. all of this to be refactored

        data = [[absDeltaReferenceTargetPeak,
                otherCloserRefPeaksToTarget,
                referencePeaksWithinLimitCount,
                targetPeaksWithinLimitCount,
                referencePeak_SNR,
                referencePeak_SNR,
                label_ID,],]
        return data

    @staticmethod
    def getFeaturesData(referencePeak, targetPeak,
                        referenceOverlapsTolerance = 0.001,
                        targetOverlapsTolerance = 0.005,
                        label_ID = None):
        """ Get the feature data for two peaks. For speed issues, don't use this in a loop, see instead _calculateScoreForDataFrame"""
        from ccpn.AnalysisScreen.lib.experimentAnalysis.Common import SampleReferenceSingletons
        sampleReferenceSingletons = SampleReferenceSingletons()
        data = ScreenMatchFeatures._getFeaturesData(referencePeak, targetPeak,
                                                    sampleReferenceSingletons=sampleReferenceSingletons,
                                                    referenceOverlapsTolerance = referenceOverlapsTolerance,
                        targetOverlapsTolerance =targetOverlapsTolerance,
                        label_ID = label_ID)
        df = pd.DataFrame(data, columns=ScreenMatchFeatures._dataFrame.columns)
        return df

    def _calculateScoreForDataFrame(self, peakMatches1D, matchingClassifier,  referenceOverlapsTolerance = 0.001,  targetOverlapsTolerance = 0.005):
        # calculate the confidenceScore
        import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
        INDEX = 'index'
        gb = peakMatches1D.groupby(mv.Target_Pid)
        orderedIndexes = []
        allData = []
        for i, ff in gb:
            referencePeakPids = ff[mv.Reference_PeakPid].values
            referencesPeakPositions = ff[mv.Reference_PeakPosition].values
            targetPeakPositions = ff[mv.Target_PeakPosition].values

            for ii, row in ff.iterrows():
                mainDfIndex = row[mv._ID]
                referencePeakPosition = row[mv.Reference_PeakPosition]
                targetPeakPosition = row[mv.Target_PeakPosition]
                # calculations
                absDeltaReferenceTargetPeak = abs(referencePeakPosition - targetPeakPosition)
                referencePeaksWithinLimit = _findClosestShifts(referencesPeakPositions, referencePeakPosition,
                                                               absDeltaReferenceTargetPeak + referenceOverlapsTolerance)
                referencePeaksWithinLimitOtherSide = _findClosestShifts(referencesPeakPositions, referencePeakPosition,
                                                                        -absDeltaReferenceTargetPeak - referenceOverlapsTolerance)
                referencePeaksWithinLimit = np.concatenate(
                    [referencePeaksWithinLimit, referencePeaksWithinLimitOtherSide])
                otherCloserRefPeaksToTarget = np.sum(referencePeaksWithinLimit < absDeltaReferenceTargetPeak) - 1
                referencePeaksWithinLimitCount = len(referencePeaksWithinLimit) - 1
                targetPeaksWithinLimitCount = len(
                    _findClosestShifts(targetPeakPositions, targetPeakPosition, targetOverlapsTolerance)) - 1
                referencePeak_SNR = row[mv.Reference_PeakSNR]
                targetPeak_SNR = row[mv.Target_PeakSNR]  # do not use target. all of this to be refactored
                label_id = None
                data = [absDeltaReferenceTargetPeak,
                        otherCloserRefPeaksToTarget,
                        referencePeaksWithinLimitCount,
                        targetPeaksWithinLimitCount,
                        referencePeak_SNR,
                        referencePeak_SNR,
                        label_id,
                        mainDfIndex ]
                allData.append(data)

        columns = list(ScreenMatchFeatures._dataFrame.columns.values)
        testData = pd.DataFrame(allData, columns= columns+[INDEX])
        testData.set_index(INDEX, drop=True, inplace=True)
        testData = testData[testData.columns[0:-1]]
        predictions = matchingClassifier.predict(testData.values)
        testData[mv.Reference_PeakMatchScore] = predictions
        toDrop = [c for c in testData.columns if c != mv.Reference_PeakMatchScore]
        testData.drop(columns=toDrop, inplace=True)
        return testData

    def _guessLabelID(self, df):
        '''
        _Internal. This is not where/how  matching scores are given by the classifier. See  matchingClassifier.predict.
        A crude approach of guessing the initial Label
        :param df: 
        :return: df with the estimated labelID (0-5).

        absDeltaReferenceTargetPeak =>  absolute delta shift between the target and the reference peak
        otherCloserRefPeaksToTarget => any other closer reference peaks matching the target peak under examination
        referencePeaksWithinLimit   => how many reference peaks are close-by (overlaps) in a defined limit (Default absDeltaReferenceTargetPeak +/- 0.01 ppm)
        targetPeaksWithinLimit      => how many target peaks are overlapped in a defined limit (Default +/- 0.001 ppm)

        - VERY_HIGH (ID 5):
                absDeltaReferenceTargetPeak   <= 0.01
                otherCloserRefPeaksToTarget   =  0
                referencePeaksWithinLimit     =  0
                targetPeaksWithinLimit        =  0
                referencePeak_SNR             >  5
                targetPeak_SNR                >  3
        
        - HIGH (ID 4):
                absDeltaReferenceTargetPeak   <= 0.05
                otherCloserRefPeaksToTarget   =  0
                referencePeaksWithinLimit     =  0
                targetPeaksWithinLimit        =  0
                referencePeak_SNR             >  4
                targetPeak_SNR                >  3
        
        - MEDIUM (ID 3):
                absDeltaReferenceTargetPeak   <= 0.05
                otherCloserRefPeaksToTarget   =  0
                referencePeaksWithinLimit     <= 1
                targetPeaksWithinLimit        <= 1
                referencePeak_SNR             >  3
                targetPeak_SNR                >  2
        
        - LOW (ID 2):
                absDeltaReferenceTargetPeak   <= 0.1
                otherCloserRefPeaksToTarget   <= 2
                referencePeaksWithinLimit     <= 2  
                targetPeaksWithinLimit        <= 2
                referencePeak_SNR             >  2
                targetPeak_SNR                >  2
        
        - VERY_LOW (ID 1):
                absDeltaReferenceTargetPeak   <= 0.3
                otherCloserRefPeaksToTarget   >  3
                referencePeaksWithinLimit     >  3  
                targetPeaksWithinLimit        >  2
                referencePeak_SNR             >  1
                targetPeak_SNR                >  1
        
        - UNLIKELY (ID 0):
                absDeltaReferenceTargetPeak   > 0.3
                otherCloserRefPeaksToTarget   >  3
                referencePeaksWithinLimit     >  3
                targetPeaksWithinLimit        >  0
                referencePeak_SNR             >  0
                targetPeak_SNR                >  0
        '''
        isLabelFuncts = [self._isLabel0, self._isLabel1, self._isLabel2,
                         self._isLabel3, self._isLabel4, self._isLabel5]
        for i, isLabel in enumerate(isLabelFuncts):
            for ix, row in df.iterrows():
                if isLabel(row)[-1]:
                    df.loc[ix, self.Label_ID_Header] = i
        return df
            
    def _isLabel5(self, df): # VERY_HIGH
        series = [(df[self.ABS_Delta_Reference_TargetPeak_Header] <= 0.01) &
                  (df[self.otherCloserRefPeaksToTargetHeader] == 0) &
                  (df[self.ReferencePeaks_withinLimit_Header] == 0) &
                  (df[self.TargetPeaks_withinLimit_Header] == 0) &
                  (df[self.ReferencePeak_SNR_Header] > 5) &
                  (df[self.TargetPeak_SNR_Header] > 5)]
        return series
    
    def _isLabel4(self, df): # HIGH
        series = [(df[self.ABS_Delta_Reference_TargetPeak_Header] <= 0.05) &
                  (df[self.otherCloserRefPeaksToTargetHeader] == 0) &
                  (df[self.ReferencePeaks_withinLimit_Header] == 0) &
                  (df[self.TargetPeaks_withinLimit_Header] == 0) &
                  (df[self.ReferencePeak_SNR_Header] > 4) &
                  (df[self.TargetPeak_SNR_Header] > 4)]
        return series
    
    def _isLabel3(self, df): # MEDIUM
        series = [(df[self.ABS_Delta_Reference_TargetPeak_Header] <= 0.05) &
                  (df[self.otherCloserRefPeaksToTargetHeader] == 0) &
                  (df[self.ReferencePeaks_withinLimit_Header] <= 1) &
                  (df[self.TargetPeaks_withinLimit_Header] <= 1) &
                  (df[self.ReferencePeak_SNR_Header] > 3) &
                  (df[self.TargetPeak_SNR_Header] > 3)]
        return series
    
    def _isLabel2(self, df): # LOW
        series = [(df[self.ABS_Delta_Reference_TargetPeak_Header] <= 0.1) &
                  (df[self.otherCloserRefPeaksToTargetHeader] <= 2) &
                  (df[self.ReferencePeaks_withinLimit_Header] <= 2) &
                  (df[self.TargetPeaks_withinLimit_Header] <= 2) &
                  (df[self.ReferencePeak_SNR_Header] > 2) &
                  (df[self.TargetPeak_SNR_Header] > 2)]
        return series
    
    def _isLabel1(self, df): # VERY_LOW
        series = [(df[self.ABS_Delta_Reference_TargetPeak_Header] <= 0.3) &
                  (df[self.otherCloserRefPeaksToTargetHeader] > 3) &
                  (df[self.ReferencePeaks_withinLimit_Header] > 3) &
                  (df[self.TargetPeaks_withinLimit_Header] > 2) &
                  (df[self.ReferencePeak_SNR_Header] > 1) &
                  (df[self.TargetPeak_SNR_Header] > 1)]
        return series

    def _isLabel0(self, df): # UNLIKELY
        series = [(df[self.ABS_Delta_Reference_TargetPeak_Header] > 0.3) &
                  (df[self.otherCloserRefPeaksToTargetHeader] > 3) &
                  (df[self.ReferencePeaks_withinLimit_Header] > 3) &
                  (df[self.TargetPeaks_withinLimit_Header] > 0) &
                  (df[self.ReferencePeak_SNR_Header] > 0) &
                  (df[self.TargetPeak_SNR_Header] > 0)]
        return series


def testScreenMatchFeatures():
    id5 = [0.00, 0, 0, 0, 20, 22, None]
    id4 = [0.03, 0, 0, 0, 15, 17, None]
    id3 = [0.05, 0, 1, 1, 14, 12, None]
    id2 = [0.10, 2, 2, 2, 10, 10, None]
    id1 = [0.23, 4, 4, 3, 9, 9, None]
    id0 = [0.45, 4, 4, 2, 5, 3, None]
    id = [0.0023, 0, 1, 3, 35, 9, None]
    data = [id5, id4, id3, id2, id1, id0, id]
    _df = pd.DataFrame(data, columns=ScreenMatchFeatures._dataFrame.columns)
    cl = ScreenMatchFeatures()
    cl.dataFrame = _df
    cl.dataFrame =  cl._guessLabelID(_df)
    # print(cl.invertedLabDict())
    # print(cl.getLabelsDict())
    print(cl.dataFrame)

# testScreenMatchFeatures()
