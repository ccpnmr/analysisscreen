#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2024"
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
__dateModified__ = "$dateModified: 2024-12-19 18:53:55 +0000 (Thu, December 19, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-05-28 10:28:42 +0000 (Sun, May 28, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================


# GUI IMPORTS
from ccpn.AnalysisScreen.gui.widgets import HitFinderWidgets as hw
from ccpn.ui.gui.widgets.PipelineWidgets import GuiPipe
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.CheckBox import CheckBox
from ccpn.ui.gui.widgets.RadioButtons import RadioButtons
from ccpn.ui.gui.widgets.DoubleSpinbox import ScientificDoubleSpinBox

#### NON GUI IMPORTS
import threading
import numpy as np
from ccpn.util.Common import percentage
from ccpn.framework.lib.pipeline.PipeBase import SpectraPipe, PIPE_SCREEN
from ccpn.core.lib.peakUtils import recalculatePeaksHeightAtPosition
from ccpn.core.lib.PeakPickers.PeakSnapping1D import snap1DPeaks
from ccpn.util.Logging import getLogger
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.HitAnalysisLib as hLib
from collections import defaultdict
from ccpn.core.lib.PeakPickers.PeakPicker1D import _find1DPositiveMaxima, _getPositionsHeights, _find1DMaximaIndexes
from ccpn.core.lib.PeakPickers.PeakSnapping1D import _1DregionsFromLimits, _getClosestHeight, _SnapFlag, _countNearUnpickedMaxima
from tqdm import tqdm
import io


#=========================================================================================
#   Attributes:
#   Used in setting the dictionary keys on _kwargs either in GuiPipe and Pipe
#=========================================================================================

PipeName = 'Copy PeakLists'
ReferenceSpectrumGroup = 'Reference_SpectrumGroup'
ControlSpectrumGroup = 'Control_SpectrumGroup'
DisplacerSpectrumGroup = 'Displacer_SpectrumGroup'
TargetSpectrumGroup = 'Target_SpectrumGroup'
SGVarNames = [ReferenceSpectrumGroup, ControlSpectrumGroup, TargetSpectrumGroup, DisplacerSpectrumGroup]
SnapNewPeak = 'Snap_Peaks'
SnapNegPeak = 'Snap_To_Negative_Peaks'
LocalAlignments = 'Optimise With Local Alignments'
RefitPeak = 'Refit_Peaks'
InitialTolerance = 'Initial_snap_distance_(ppm)'
MaxTolerance = 'Max_snap_distance_(ppm)'
ToleranceSteps = 'Snap_distance_increase(ppm)'
ToleranceFoM = 'Skip_Below_Merit'
UpdateFoM = 'Update_Merit'
UsePeakList = 'Destination_PeakList'
PeakProperties = 'Peak_Properties'
Limits = 'Limits'
Original = 'Same_as_Origin'
AtPosition = 'Recalculate_Height_Only'
Snapped = 'Snap_To_Extremum'
HeightOptions = [Snapped, AtPosition, Original]
Last = 'Last'
New = 'New'
PlistOptions = [Last, New]
defaultPeakListIndice = -1
DefaultSnap = True
DefaultRefit = False
DefaultTolerance = 0.300  #ppm
DefaultMaximumTolerance = 1  #ppm
DefaultStepTolerance = 0.1  #ppm
DefaultToleranceFoM = 0.5  #ppm
DefaultOptimiseReferencing = True
DefaultSnapToNegative = False
DefaultLocalAlignments = True
DefaultUpdateFigureOfMerit = False


#=========================================================================================
# ALGORITHM
#=========================================================================================

def dtw(x, y):
    cost_matrix = np.zeros((len(x), len(y)))

    for i in range(len(x)):
        for j in range(len(y)):
            cost_matrix[i, j] = (x[i] - y[j])**2

    accumulated_cost = np.zeros_like(cost_matrix)
    accumulated_cost[0, 0] = cost_matrix[0, 0]

    for i in range(1, len(x)):
        accumulated_cost[i, 0] = cost_matrix[i, 0] + accumulated_cost[i - 1, 0]

    for j in range(1, len(y)):
        accumulated_cost[0, j] = cost_matrix[0, j] + accumulated_cost[0, j - 1]

    for i in range(1, len(x)):
        for j in range(1, len(y)):
            accumulated_cost[i, j] = cost_matrix[i, j] + min(
                    accumulated_cost[i - 1, j],  # insertion
                    accumulated_cost[i, j - 1],  # deletion
                    accumulated_cost[i - 1, j - 1]  # match
                    )

    i, j = len(x) - 1, len(y) - 1
    path = [(i, j)]

    while i > 0 or j > 0:
        if i == 0:
            cell = (0, j - 1)
        elif j == 0:
            cell = (i - 1, 0)
        else:
            neighbors = [(i - 1, j), (i, j - 1), (i - 1, j - 1)]
            costs = [accumulated_cost[n] for n in neighbors]
            cell = neighbors[np.argmin(costs)]

        path.insert(0, cell)
        i, j = cell

    return path


def _getSegmentsForPoints(points, thresholdFactor=2.0):
    """
    Implements a segmentation algorithm that partitions a given one-dimensional array of points into contiguous segments based on the
    distances between consecutive points. The segmentation criterion is defined by a threshold, which is determined as the minimum
    difference between adjacent points multiplied by a user-defined threshold factor.
    In summary: Given an array of points, break the array in segments if the distance between two consecutive points is much larger than a threshold.
     Threshold given by the  minimum delta times a dlta factor
    :return: tuple of
        -) list of limits between the segments
        -) limits pairs, list of tuple of two
        -) the original points divided in list of list as the found segments.
    example:
        pnts = [ 10, 12,  51.1, 52.6,  121, 122.3,  135.7, 137.1, 138.6, 152, 153]
        limits, limitPairs, segments = _getSegmentsForPoints(points, thresholdFactor=2)
        results:
        segments ==> [[10, 12], [51.1, 52.6], [121, 122.3], [135.7, 137.1, 138.6], [152, 153]]
        limitPairs ==> [(8.0, 31.55), (31.55, 86.8), (86.8, 129.0), (129.0, 145.3), (145.3, 155.0)]
        limits ==> [8.0, 31.55, 86.8, 129.0, 145.3, 155.0]
    """
    deltas = np.diff(points)
    deltas = np.abs(deltas)
    me = np.median(deltas)
    limits, limitPairs, segments = [], [], []
    if len(deltas) == 0:
        return limits, limitPairs, segments
    threshold = np.nanmin(deltas) * thresholdFactor
    # threshold = np.min(deltas) + np.min(deltas)/2
    currentSegment = [points[0]]
    for i in range(len(deltas)):
        if abs(deltas[i]) > threshold:
            segments.append(currentSegment)
            currentSegment = [points[i + 1]]
            # Get the distance between two segments
            halfDistance = np.mean([points[i], points[i + 1]])
            limits.append(halfDistance)
        else:
            currentSegment.append(points[i + 1])
    segments.append(currentSegment)
    left = points[0] - me
    right = points[-1] + me
    limits = [left] + limits + [right]
    limitsArray = np.array(limits)
    limitPairs = [(limitsArray[i], limitsArray[i + 1]) for i in range(len(limitsArray) - 1)]
    return limits, limitPairs, segments


def _peaksWithinLimits(peaks, minLim, maxLim):
    points = np.array([obj.pointPositions[0] for obj in peaks])
    peaks = np.array(peaks)
    indices = np.where(np.logical_and(points >= minLim, points <= maxLim))[0]
    filteredPeaks = peaks[indices]
    return filteredPeaks


def _localAlignFromPeaks(newDestinationPeaks, points, originSpectrum, x1, y1, x2, y2, maxDeltaAllowed):
    #   divide peaks in segments. So we can determine and  apply a shift prior to the snapping
    """
    The input points are sorted and then divided into segments based on their distances from adjacent points. The segmentation uses a threshold factor
    to determine the boundaries between segments, ensuring that large gaps between points indicate separate regions.

    :param newDestinationPeaks:
    :param points:
    :param originSpectrum:
    :param x1:
    :param y1:
    :param x2:
    :param y2:
    :param maxDeltaAllowed:
    :return:
    """
    points = sorted(points)
    limits, limitPairs, segments = _getSegmentsForPoints(points, thresholdFactor=2)
    if len(limitPairs) == 0:
        return
    mh1 = float(np.median(y1) + 3 * np.std(y1))
    mh2 = float(np.median(y2) + 3 * np.std(y2))
    for i, pair in enumerate(limitPairs):
        leftLimit = pair[0]
        rightLimit = pair[1]
        ppmLeft = originSpectrum.point2ppm(leftLimit, originSpectrum.axisCodes[0])
        ppmRight = originSpectrum.point2ppm(rightLimit, originSpectrum.axisCodes[0])
        x1f, y1f = _1DregionsFromLimits(x1, y1, limits=[ppmLeft, ppmRight])
        x2f, y2f = _1DregionsFromLimits(x2, y2, limits=[ppmLeft, ppmRight])

        # get Deltas

        positions1, heights1 = _getPositionsHeights(x1f, y1f, mh1)
        positions2, heights2 = _getPositionsHeights(x2f, y2f, mh2)
        deltaShift = 0
        lenPositions1 = len(positions1)
        lenPositions2 = len(positions2)

        if lenPositions1 == 0 or lenPositions2 == 0:
            deltaShift = 0
        else:
            path = dtw(positions1, positions2)
            deltas = np.array([positions2[j] - positions1[i] for i, j in path])
            maxDelta = 1
            minDelta = -maxDelta  #ppm
            mask = (deltas >= minDelta) & (deltas <= maxDelta)
            deltas = deltas[mask]
            absDeltas = np.abs(deltas)
            if len(deltas) == 0:
                deltaShift = 0
            else:
                if lenPositions1 != lenPositions2:  # This case is tough, we have different lengths of  input which creates false positives in the alignment.
                    minDeltaShift = np.argmin(absDeltas)
                    deltaShift = deltas[minDeltaShift]
                else:
                    deltaShift = np.nanmedian(deltas)

        localPeaks = _peaksWithinLimits(newDestinationPeaks, leftLimit, rightLimit)
        for newPeak in localPeaks:
            position = newPeak.position[0]
            newPeak.position = [position + deltaShift]
            newPeak._localRereferencing = deltaShift


#=========================================================================================
# GUI PIPE
#=========================================================================================

class CopyPeakListsBetweenSGroupsGuiPipe(GuiPipe):
    pipeName = PipeName

    def __init__(self, name=pipeName, parent=None, project=None, **kw):
        super().__init__(parent=parent, name=name, project=project, **kw)
        self.parent = parent

        row = 0
        hw._addSGpulldowns(self, row, SGVarNames)
        row += len(SGVarNames)

        self.copyToPeaksLabel = Label(self.pipeFrame, UsePeakList, grid=(row, 0))
        setattr(self, UsePeakList, RadioButtons(self.pipeFrame,
                                                texts=PlistOptions, selectedInd=0,
                                                direction='h',
                                                callback=None, grid=(row, 1)))
        row += 1
        self.peakHeightLabel = Label(self.pipeFrame, PeakProperties, grid=(row, 0))
        setattr(self, PeakProperties, RadioButtons(self.pipeFrame,
                                                   texts=HeightOptions, selectedInd=0,
                                                   direction='h',
                                                   callback=None, grid=(row, 1)))
        row += 1
        self.refitLabel = Label(self.pipeFrame, text=RefitPeak, grid=(row, 0))
        setattr(self, RefitPeak, CheckBox(self.pipeFrame, value=DefaultRefit, grid=(row, 1)))

        row += 1
        self.tolleranceFoMLabel = Label(self.pipeFrame, text=ToleranceFoM, grid=(row, 0))
        setattr(self, ToleranceFoM, ScientificDoubleSpinBox(self.pipeFrame, value=DefaultToleranceFoM, min=0,
                                                            step=0.1, decimals=3, grid=(row, 1)))

        row += 1
        self.rereferenceSpectra = Label(self.pipeFrame, LocalAlignments, grid=(row, 0))
        setattr(self, LocalAlignments, CheckBox(self.pipeFrame, checked=DefaultLocalAlignments,
                                                callback=None, grid=(row, 1)))
        self._updateWidgets()

    def _updateWidgets(self):
        self._setSpectrumGroupPullDowns(SGVarNames, headerEnabled=True)


#=========================================================================================
# PIPE
#=========================================================================================

class CopyPeakListsBetweenSGroupsPipe(SpectraPipe):
    """
    Apply  phasing to all the spectra in the pipeline
    """

    guiPipe = CopyPeakListsBetweenSGroupsGuiPipe
    pipeName = PipeName
    pipeCategory = PIPE_SCREEN

    _kwargs = {
        ReferenceSpectrumGroup: 'ReferenceSpectrumGroup.pid',
        ControlSpectrumGroup  : 'ControlSpectrumGroup.pid',  # this will be replaced by the SG pid in the gui
        TargetSpectrumGroup   : 'TargetSpectrumGroup.pid',
        DisplacerSpectrumGroup: 'DisplacerSpectrumGroup.pid',
        UsePeakList           : Last,
        InitialTolerance      : DefaultTolerance,
        ToleranceFoM          : DefaultToleranceFoM,
        PeakProperties        : Snapped,
        SnapNegPeak           : DefaultSnapToNegative,
        LocalAlignments       : DefaultLocalAlignments,
        MaxTolerance          : DefaultMaximumTolerance,
        RefitPeak             : DefaultRefit,
        }

    def runPipe(self, spectra, **kwargs):
        '''
        :param spectra: inputData
        :return: spectra
        '''
        self.pipeline._set1DRawDataDict()  # we need to refresh the rawData as we shift the values
        pipeIndex = kwargs.get('pipeIndex')
        rawDataDict = self.pipeline._rawDataDict
        maxDeltaAllowed = 1  # ppm
        referenceSpectrumGroup = self._getSpectrumGroup(self._kwargs[ReferenceSpectrumGroup])
        controlSpectrumGroup = self._getSpectrumGroup(self._kwargs[ControlSpectrumGroup])
        targetSpectrumGroup = self._getSpectrumGroup(self._kwargs[TargetSpectrumGroup])
        displacerSpectrumGroup = self._getSpectrumGroup(self._kwargs[DisplacerSpectrumGroup])
        groups = [controlSpectrumGroup, targetSpectrumGroup, displacerSpectrumGroup]
        doLocalAlignments = self._kwargs[LocalAlignments]
        refit = self._kwargs[RefitPeak]
        snrThreshold = 5

        _spectra = []
        destinationSpectrumGroups = []
        for sg in groups:
            if sg is not None:
                destinationSpectrumGroups.append(sg)
                _spectra.extend(sg.spectra)

        self.pipeline._updateTheNoiseSDBase(_spectra, rawDataDict)
        createNewPL = True if self._kwargs[UsePeakList] == New else False
        keepAllProperties = self._kwargs[PeakProperties] == Original
        keepPos = self._kwargs[PeakProperties] == AtPosition
        tolerance = DefaultTolerance
        toleranceFoM = self._kwargs[ToleranceFoM]

        if self.project is None:
            return spectra

        if referenceSpectrumGroup is None or len(destinationSpectrumGroups) is None:
            return spectra

        _groups = [referenceSpectrumGroup] + destinationSpectrumGroups
        # Copy peaks from A to B, B to C, C to D, etc.
        _groups = [referenceSpectrumGroup] + destinationSpectrumGroups
        getLogger().info(f'Copying peaks started...')
        copiedPeaks = defaultdict(list)
        copiedPeakLists = []
        totOuterIter = len(_groups) - 1

        for k in range(totOuterIter):
            originSpectrumGroup = _groups[k]
            destinationSpectrumGroup = _groups[k + 1]

            for i, originSpectrum in enumerate(originSpectrumGroup.spectra):
                if not self.pipeline.isRunning:
                    raise RuntimeError('Pipeline is stopped')

                referenceSpectrum = referenceSpectrumGroup.spectra[i]
                referencePeakList = referenceSpectrum.peakLists[defaultPeakListIndice]
                originPeakList = originSpectrum.peakLists[defaultPeakListIndice]
                destinationSpectra = destinationSpectrumGroup.spectra
                destinationSpectrum = destinationSpectra[i]
                x1, y1 = originSpectrum.positions, originSpectrum.intensities
                x2, y2 = destinationSpectrum.positions, destinationSpectrum.intensities
                getLogger().info(f'Copying Peaks from {originSpectrum.pid} to {destinationSpectrum.pid}. ')
                if createNewPL:
                    destinationPeakList = destinationSpectrum.newPeakList()  # if None a new peakList will be created
                else:
                    destinationPeakList = destinationSpectrum.peakLists[-1]
                    self.project.deleteObjects(*destinationPeakList.peaks)
                copiedPeakLists.append(destinationPeakList)
                originPeaks = originPeakList.peaks
                # first, lets copy in bulk
                newDestinationPeaks = []
                for referencePeak, originPeak in zip(referencePeakList.peaks,
                                                     originPeakList.peaks):  #they must be the same length, as we just copied!
                    newDestinationPeak = originPeak.copyTo(destinationPeakList)
                    copiedPeaks[referencePeak].append(newDestinationPeak)
                    newDestinationPeaks.append(newDestinationPeak)

                # apply local shifts to groups of peaks
                if doLocalAlignments:
                    points = np.array([pk.pointPositions[0] for pk in originPeaks if pk.figureOfMerit >= toleranceFoM])
                    if len(points) > 0:
                        _localAlignFromPeaks(newDestinationPeaks, points, originSpectrum, x1, y1, x2, y2,
                                             maxDeltaAllowed)

                # finally we snap the peaks to new maxima.
                if keepAllProperties:
                    continue
                elif keepPos:
                    recalculatePeaksHeightAtPosition(destinationPeakList.peaks)
                else:
                    # getLogger().info(f'Snapping peaks for {destinationPeakList.pid}...')
                    snap1DPeaks(destinationPeakList.peaks,
                                ppmLimit=tolerance,
                                figOfMeritLimit=toleranceFoM,
                                rawDataDict=rawDataDict, )

                if refit:
                    from ccpn.core.lib.PeakPickers.PeakPicker1D import PeakPicker1D

                    picker = PeakPicker1D(destinationSpectrum)
                    picker.fitExistingPeaks(destinationPeakList.peaks, calculateVolume=True)

            self._correctPeakPositionsAfterSnap(copiedPeaks, controlSpectrumGroup, targetSpectrumGroup, rawDataDict,
                                                snrThreshold=snrThreshold)
            for copiedPeakList in copiedPeakLists:
                foundNearUnpickedMaxima = _countNearUnpickedMaxima(copiedPeakList.peaks)
                for pk, unpicked in zip(copiedPeakList.peaks, foundNearUnpickedMaxima):
                    if pk.figureOfMerit >= toleranceFoM:
                        if unpicked > 0:
                            if (snapFlag := pk._snapFlag) is not None and snapFlag < 0:
                                pk._snapFlag = _SnapFlag.UNSNAPPED_BUT_CANDIDATES.value
                            elif pk.signalToNoiseRatio <= snrThreshold:
                                pk._snapFlag = _SnapFlag.UNSNAPPED_BUT_CANDIDATES.value

        return spectra

    @staticmethod
    def _correctPeakPositionsAfterSnap(copiedPeaks, controlSpectrumGroup, targetSpectrumGroup, rawDataDict,
                                       snrThreshold):
        ## we need to go each peakGroup and check if some peaks were snapped and other not
        # check all deltas ref-cont-targ
        # if ctr-targ-disp delta is too far from std. recalculate peak at control height-  give  snapFlag < 0

        # calculate the delta distance between the pair of peaks.
        allDeltas = []
        for originPeak, groupPeaks in copiedPeaks.items():
            positions = [pk.position for pk in groupPeaks]
            positions = np.array(positions)
            positions = positions.flatten()
            deltas = np.diff(positions)
            if len(deltas) > 0:
                allDeltas.append(abs(deltas[0]))
        #  get automatically the most sensible threshold value based on the total deltas
        meDelta = np.mean(allDeltas)
        stdDelta = np.std(allDeltas)
        minDelta = meDelta + stdDelta
        maxDelta = meDelta + 3 * stdDelta
        for originPeak, groupPeaks in copiedPeaks.items():
            positions = [pk.position for pk in groupPeaks]
            positions = np.array(positions)
            positions = positions.flatten()
            deltas = np.diff(positions)
            if len(deltas) > 0:
                _delta = abs(deltas[0])
                if _delta >= minDelta:
                    ## this is a wrong snap so put the peak back at the original reference position and get the height at position and assign a snap flag
                    controlPeak = None
                    for pk in groupPeaks:
                        if pk.spectrum in controlSpectrumGroup.spectra:
                            controlPeak = pk
                        elif pk.spectrum in targetSpectrumGroup.spectra:
                            targetPeak = pk
                        else:
                            continue
                    if controlPeak:
                        cntrPeakSNr = controlPeak.signalToNoiseRatio
                        if not cntrPeakSNr:
                            continue

                        toBeReverted = False
                        newSnapFlag = None

                        if cntrPeakSNr <= snrThreshold:
                            toBeReverted = True
                            newSnapFlag = _SnapFlag.CLOSEST_HEIGHT_AT_POS.value

                        elif _delta >= maxDelta:  # decided after manual inspections
                            newSnapFlag = _SnapFlag.UNSNAPPED_BUT_CANDIDATES.value

                        if toBeReverted:
                            for pk in groupPeaks:
                                spectrum = pk.spectrum
                                if spectrum not in rawDataDict:
                                    x, y = np.array(spectrum.positions), np.array(spectrum.intensities)
                                else:
                                    x, y = rawDataDict.get(spectrum)
                                pk.position = originPeak.position
                                height = float(_getClosestHeight(x, y, pk.position, pk.height))
                                pk.height = height
                                if newSnapFlag:
                                    pk._snapFlag = newSnapFlag


CopyPeakListsBetweenSGroupsPipe.register()  # Registers the pipe in the pipeline
